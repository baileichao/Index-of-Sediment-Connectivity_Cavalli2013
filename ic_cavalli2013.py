"""
计算 Cavalli et al. (2013) 修正的泥沙连通性指数 IC。

参考:
  Borselli et al. (2008), CATENA 75:268-277.
    IC = log10(Dup / Ddn)
    Dup = W_bar * S_bar * sqrt(A)
    Ddn = sum_i d_i / (W_i * S_i)
  Cavalli et al. (2013), Geomorphology 188:31-41.
    使用 D-infinity (Tarboton, 1997) 多流向;
    使用地表粗糙度指数 RI 计算权重 W = 1 - RI/RI_max;
    坡度 S = tan(theta), 限制在 [0.005, 1.0].

实现细节参考 SedInConnect 2.3 (Crema & Cavalli, 2018) 及 sedlink-core:
  - 洼地填充: priority flood (pyflwdir), 平坦区用 D8 导向;
  - 流向: D-infinity 主/次接收像元及流量分数;
  - 上游汇流: 按 D-infinity 分数拓扑累积;
  - 下游分量: 沿主接收像元追踪到最近河网 (汇流面积阈值) 并记忆化;
  - 河道像元 Ddn=0, IC 截断到 [-10, 10] (SedInConnect 中河道设为 NoData).
"""

import os
import sys
import time
import numpy as np
import rasterio
from numba import njit
import pyflwdir as pf
import pyflwdir.dem as pfdem

# ----------------------------------------------------------------------------
# 参数
# ----------------------------------------------------------------------------
DEM_PATH = r"C:/Users/Belei/WorkBuddy/2026-12-04-09-20-43/data/dem_test.tif"
OUT_DIR = r"C:/Users/Belei/WorkBuddy/2026-12-04-09-20-43/output"

STREAM_THRESHOLD = 1000   # 河道起始汇流像元数 (SedInConnect 默认)
MIN_SLOPE = 0.005         # Cavalli 2013
MAX_SLOPE = 1.0
MIN_WEIGHT = 0.001
ROUGHNESS_WINDOW = 5      # Cavalli 2008/2013 常用 5x5
NODATA = -9999.0

SQRT2 = np.sqrt(2.0)

# 方向: 0=E, 1=NE, 2=N, 3=NW, 4=W, 5=SW, 6=S, 7=SE (逆时针)
DC = np.array([1, 1, 0, -1, -1, -1, 0, 1], dtype=np.int64)
DR = np.array([0, -1, -1, -1, 0, 1, 1, 1], dtype=np.int64)


# ----------------------------------------------------------------------------
# 核心计算函数 (numba)
# ----------------------------------------------------------------------------
@njit(cache=False)
def _roughness_index(z, valid, ncols, nrows, half):
    """Cavalli 粗糙度指数 RI = 移动窗口内高程残差的标准差 (总体标准差)."""
    n = z.size
    ri = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if not valid[i]:
            continue
        r = i // ncols
        c = i % ncols
        r0 = max(0, r - half)
        r1 = min(nrows - 1, r + half)
        c0 = max(0, c - half)
        c1 = min(ncols - 1, c + half)
        s = 0.0
        cnt = 0
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                j = rr * ncols + cc
                if valid[j]:
                    s += z[j]
                    cnt += 1
        if cnt == 0:
            continue
        mean = s / cnt
        ss = 0.0
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                j = rr * ncols + cc
                if valid[j]:
                    d = z[j] - mean
                    ss += d * d
        ri[i] = np.sqrt(ss / cnt)
    return ri


@njit(cache=False)
def _d8_slope(filled, d8_ds, valid, ncols, dx, min_s, max_s):
    """沿 D8 最陡下坡方向的坡度梯度 (TauDEM sd8)，裁剪到 [min_s, max_s]。"""
    n = filled.size
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if not valid[i]:
            continue
        ds = d8_ds[i]
        if ds < 0 or ds >= n or ds == i or not valid[ds]:
            out[i] = min_s
            continue
        r = i // ncols
        c = i % ncols
        rd = ds // ncols
        cd = ds % ncols
        dist = dx * SQRT2 if (abs(r - rd) + abs(c - cd)) == 2 else dx
        grad = (filled[i] - filled[ds]) / dist
        if grad < min_s:
            grad = min_s
        elif grad > max_s:
            grad = max_s
        out[i] = grad
    return out


@njit(cache=False)
def _dinf_receivers(filled, valid, d8_ds, ncols, nrows, dx):
    """Tarboton D-infinity: 返回两个接收像元及流量分数."""
    n = filled.size
    rec1 = np.full(n, -1, dtype=np.int64)
    rec2 = np.full(n, -1, dtype=np.int64)
    fr1 = np.zeros(n, dtype=np.float64)
    fr2 = np.zeros(n, dtype=np.float64)
    dc = DC
    dr = DR
    # 位移向量 (m), y 向北为正 => 行号增加对应 y 减小
    vx = dc * dx
    vy = -dr * dx
    quarter = np.pi / 4.0

    for i in range(n):
        if not valid[i]:
            continue
        r = i // ncols
        c = i % ncols
        z0 = filled[i]

        # 8 邻域坡度
        slope = np.full(8, -1.0e30, dtype=np.float64)
        nbr = np.full(8, -1, dtype=np.int64)
        for k in range(8):
            nr = r + dr[k]
            nc = c + dc[k]
            if nr < 0 or nr >= nrows or nc < 0 or nc >= ncols:
                continue
            j = nr * ncols + nc
            if not valid[j]:
                continue
            nbr[k] = j
            dist = dx if (dc[k] == 0 or dr[k] == 0) else dx * SQRT2
            slope[k] = (z0 - filled[j]) / dist

        k0 = 0
        maxs = slope[0]
        for k in range(1, 8):
            if slope[k] > maxs:
                maxs = slope[k]
                k0 = k

        if maxs <= 0.0:  # 洼地/平坦 -> 使用 D8 导向
            ds = d8_ds[i]
            if ds >= 0 and ds < n and ds != i and valid[ds]:
                rec1[i] = ds
                fr1[i] = 1.0
            continue

        kL = (k0 + 7) % 8
        kR = (k0 + 1) % 8
        if slope[kL] > slope[kR]:
            a = kL
            b = k0
        else:
            a = k0
            b = kR

        ja = nbr[a]
        jb = nbr[b]
        if ja < 0 and jb < 0:
            rec1[i] = k0 if nbr[k0] >= 0 else -1
            if nbr[k0] >= 0:
                fr1[i] = 1.0
            continue

        if ja >= 0 and jb >= 0:
            dropa = z0 - filled[ja]
            dropb = z0 - filled[jb]
            det = vx[a] * vy[b] - vy[a] * vx[b]
            if abs(det) < 1.0e-12:
                wa = 1.0
                wb = 0.0
            else:
                gx = (dropa * vy[b] - dropb * vy[a]) / det
                gy = (vx[a] * dropb - vx[b] * dropa) / det
                theta = np.arctan2(gy, gx)
                if theta < 0.0:
                    theta += 2.0 * np.pi
                alpha = a * quarter
                while alpha >= 2.0 * np.pi:
                    alpha -= 2.0 * np.pi
                offset = theta - alpha
                if offset < 0.0:
                    offset += 2.0 * np.pi
                if offset > np.pi:
                    offset -= 2.0 * np.pi
                wb = offset / quarter
                if wb < 0.0:
                    wb = 0.0
                if wb > 1.0:
                    wb = 1.0
                wa = 1.0 - wb
        elif ja >= 0:
            wa = 1.0
            wb = 0.0
        else:
            wa = 0.0
            wb = 1.0

        if ja < 0:
            wa = 0.0
            wb = 1.0
        if jb < 0:
            wb = 0.0
            wa = 1.0

        rec1[i] = ja
        fr1[i] = wa
        rec2[i] = jb
        fr2[i] = wb
        if wa <= 0.0:
            rec1[i] = -1
        if wb <= 0.0:
            rec2[i] = -1
    return rec1, rec2, fr1, fr2


@njit(cache=False)
def _topo_order(rec1, rec2, fr1, fr2, valid):
    n = valid.size
    indeg = np.zeros(n, dtype=np.int32)
    for i in range(n):
        if not valid[i]:
            continue
        ds = rec1[i]
        if ds >= 0 and fr1[i] > 0.0:
            indeg[ds] += 1
        ds = rec2[i]
        if ds >= 0 and fr2[i] > 0.0:
            indeg[ds] += 1
    queue = np.empty(n, dtype=np.int64)
    head = 0
    tail = 0
    for i in range(n):
        if valid[i] and indeg[i] == 0:
            queue[tail] = i
            tail += 1
    order = np.empty(n, dtype=np.int64)
    k = 0
    while head < tail:
        i = queue[head]
        head += 1
        order[k] = i
        k += 1
        ds = rec1[i]
        if ds >= 0 and fr1[i] > 0.0:
            indeg[ds] -= 1
            if indeg[ds] == 0:
                queue[tail] = ds
                tail += 1
        ds = rec2[i]
        if ds >= 0 and fr2[i] > 0.0:
            indeg[ds] -= 1
            if indeg[ds] == 0:
                queue[tail] = ds
                tail += 1
    # 理论上不应有环; 若有则按任意顺序追加
    for i in range(n):
        if valid[i] and indeg[i] > 0:
            order[k] = i
            k += 1
    return order[:k]


@njit(cache=False)
def _accumulate(order, rec1, rec2, fr1, fr2, w, s):
    n = w.size
    acc = np.ones(n, dtype=np.float64)
    sum_w = w.copy()
    sum_s = s.copy()
    for q in range(order.size):
        i = order[q]
        ds = rec1[i]
        if ds >= 0 and fr1[i] > 0.0:
            f = fr1[i]
            acc[ds] += acc[i] * f
            sum_w[ds] += sum_w[i] * f
            sum_s[ds] += sum_s[i] * f
        ds = rec2[i]
        if ds >= 0 and fr2[i] > 0.0:
            f = fr2[i]
            acc[ds] += acc[i] * f
            sum_w[ds] += sum_w[i] * f
            sum_s[ds] += sum_s[i] * f
    return acc, sum_w, sum_s


@njit(cache=False)
def _ddn_d8(valid, stream, d8_ds, ws, ncols, dx):
    """
    按 SedInConnect / Crema & Cavalli (2018) 的 D8 加权流长计算 Ddn:
        Ddn = sum( d_step * (ws_up + ws_down) / 2 ),  ws = 1/(W*S)
    目标(河道)像元 Ddn=0; 直接汇入目标的像元 Ddn 也置 0 (随后改为 1)。
    """
    n = valid.size
    ddn = np.full(n, np.nan, dtype=np.float64)
    unreachable = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        if stream[i]:
            ddn[i] = 0.0

    path_i = np.empty(n, dtype=np.int64)
    path_v = np.empty(n, dtype=np.float64)
    for start in range(n):
        if not valid[start] or stream[start] or unreachable[start]:
            continue
        if not np.isnan(ddn[start]):
            continue
        plen = 0
        cur = start
        while True:
            if not np.isnan(ddn[cur]) or unreachable[cur]:
                break
            nxt = d8_ds[cur]
            if nxt < 0 or nxt >= n or nxt == cur or not valid[nxt]:
                unreachable[cur] = True
                break
            if stream[nxt]:
                # 与目标相邻: 与官方脚本一致, 该像元 Ddn 记为 0
                ddn[cur] = 0.0
                break
            if plen >= n:
                break
            r = cur // ncols
            c = cur % ncols
            rd = nxt // ncols
            cd = nxt % ncols
            dist = dx * SQRT2 if (abs(r - rd) + abs(c - cd)) == 2 else dx
            contribution = dist * 0.5 * (ws[cur] + ws[nxt])
            path_i[plen] = cur
            path_v[plen] = contribution
            plen += 1
            cur = nxt
        if np.isnan(ddn[cur]):
            unreachable[cur] = True
            for p in range(plen):
                unreachable[path_i[p]] = True
        else:
            cum = ddn[cur]
            for p in range(plen - 1, -1, -1):
                cum += path_v[p]
                ddn[path_i[p]] = cum
    return ddn


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def compute_ic(dem_path, out_dir, stream_threshold=STREAM_THRESHOLD,
               roughness_window=ROUGHNESS_WINDOW, target_shp=None, log=print):
    """
    计算 IC 并写出栅格，返回统计信息字典。

    target_shp: 可选的目标汇 shapefile（多边形/线）；给定后按该目标计算 IC，
                与 SedInConnect_target.py 一致；不给则按汇流面积阈值提取河网。
    """
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    with rasterio.open(dem_path) as ds:
        dem = ds.read(1).astype(np.float32)
        profile = ds.profile.copy()
        transform = ds.transform
        crs = ds.crs
        nodata_src = ds.nodata
        dx = abs(transform.a)
        rows, cols = dem.shape

    valid = (dem != nodata_src) & np.isfinite(dem)
    z = np.where(valid, dem, -9999.0).astype(np.float32)
    log(f"[1/7] DEM {cols}x{rows}, 分辨率 {dx:.2f} m, 有效像元 {valid.sum()}")

    # 洼地填充 + D8 平坦导向
    t = time.time()
    filled, d8 = pfdem.fill_depressions(
        z, nodata=-9999.0, outlets="edge", max_depth=-1.0, connectivity=8
    )
    filled = filled.astype(np.float64)
    d8_ds = pf.from_array(d8, ftype="d8", mask=valid).idxs_ds
    log(f"[2/7] 洼地填充完成 {time.time()-t:.1f}s")

    # 粗糙度权重 W (与 cavalli_roughness.py 一致: 基于原始 DTM, 5x5 窗口)
    t = time.time()
    ri = _roughness_index(z.astype(np.float64).ravel(), valid.ravel(), cols, rows, roughness_window // 2)
    ri[~valid.ravel()] = np.nan
    ri_max = np.nanmax(ri)
    w = 1.0 - ri / ri_max
    w = np.clip(np.nan_to_num(w, nan=0.0), MIN_WEIGHT, 1.0)
    log(f"[3/7] 粗糙度 RI_max={ri_max:.2f} m, W 范围 [{w[valid.ravel()].min():.4f}, {w[valid.ravel()].max():.4f}] {time.time()-t:.1f}s")

    # 坡度: 沿 D8 最陡下坡方向 (等同于 TauDEM sd8), 裁剪到 [0.005, 1]
    s = _d8_slope(filled.ravel(), d8_ds, valid.ravel(), cols, dx, MIN_SLOPE, MAX_SLOPE)
    log("[4/7] 流向坡度计算完成")

    # D-infinity 接收像元
    t = time.time()
    rec1, rec2, fr1, fr2 = _dinf_receivers(filled.ravel(), valid.ravel(), d8_ds, cols, rows, dx)
    order = _topo_order(rec1, rec2, fr1, fr2, valid.ravel())
    log(f"[5/7] D-infinity 流向/拓扑排序完成 {time.time()-t:.1f}s")

    # 上游累积
    acc, sum_w, sum_s = _accumulate(order, rec1, rec2, fr1, fr2, w, s)
    acc[~valid.ravel()] = 0.0

    # 目标汇: 优先使用用户给定的 shapefile, 否则按汇流阈值提取河网
    if target_shp:
        import shapefile
        from rasterio import features as rfeatures
        sf = shapefile.Reader(str(target_shp))
        geoms = [sh.__geo_interface__ for sh in sf.shapes()]
        if not geoms:
            raise ValueError("目标 shapefile 中没有要素")
        tgt = rfeatures.rasterize(
            geoms, out_shape=(rows, cols), transform=transform,
            fill=0, default_value=1, all_touched=False,
        ).astype(bool)
        stream = valid.ravel() & tgt.ravel()
        if stream.sum() == 0:
            raise ValueError("目标 shapefile 与 DEM 范围没有重叠，请检查坐标系是否一致")
        log(f"[6/7] 已栅格化目标 shapefile, 目标像元 {stream.sum()} 个")
    else:
        stream = valid.ravel() & (acc >= stream_threshold)
        log(f"[6/7] 汇流累积完成, 河道像元 {stream.sum()} "
              f"({100*stream.sum()/valid.sum():.2f}%), 阈值 {stream_threshold} 像元")

    # Ddn: D8 加权流长, ws = 1/(W*S), 与 SedInConnect_target.py 一致
    t = time.time()
    flat = valid.ravel()
    ws = np.divide(1.0, w * s, out=np.zeros_like(w), where=(w > 0) & (s > 0))
    ddn = _ddn_d8(flat, stream, d8_ds, ws, cols, dx)
    # 官方脚本将 Ddn=0 的像元（河道本身、直接汇入河道者）统一置 1 以避免除零。
    # 这里对河道像元同样处理，使河道也能计算出有限 IC（否则河道为 NoData，
    # 在 ArcGIS 中表现为"沟道中心空洞、两侧高值"的错误观感）。
    ddn[flat & (ddn <= 0.0)] = 1.0
    log(f"[7/7] Ddn (D8 加权流长) 追踪完成 {time.time()-t:.1f}s")

    # Dup 与 IC
    w_bar = np.divide(sum_w, acc, out=np.zeros_like(sum_w), where=acc > 0)
    s_bar = np.divide(sum_s, acc, out=np.zeros_like(sum_s), where=acc > 0)
    a_up = np.sqrt(acc * dx * dx)
    dup = w_bar * s_bar * a_up

    ic = np.full(valid.size, np.nan, dtype=np.float64)
    ok = flat & ~np.isnan(ddn) & (ddn > 0) & (dup > 0)
    ic[ok] = np.log10(dup[ok] / ddn[ok])
    # Cavalli 2013 / SedInConnect 原版不对 IC 做截断。
    # 主结果保留河道像元的有限 IC（河道 Dup 最大、Ddn 最小，因此 IC 为全图最高），
    # 另输出一份与官方 SedInConnect 一致的 NoData 版本。
    ic_main = ic.copy()
    ic_official = ic.copy()
    ic_official[stream] = np.nan

    # 输出
    def write(name, arr, dtype=np.float32, nodata=NODATA):
        out = np.full((rows, cols), nodata, dtype=dtype)
        out.ravel()[:] = np.where(np.isfinite(arr), arr, nodata)
        prof = profile.copy()
        prof.update(dtype=dtype, nodata=nodata, count=1, compress="deflate")
        path = os.path.join(out_dir, name)
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(out.astype(dtype), 1)
            dst.set_band_description(1, name)
        log("写出 " + str(path))

    write("IC_Cavalli2013.tif", ic_main)
    write("IC_Cavalli2013_nodata.tif", ic_official)
    write("Dup.tif", np.where(flat, dup, np.nan))
    write("Ddn.tif", ddn)
    write("Weight_W.tif", np.where(flat, w, np.nan))
    write("FlowAcc.tif", np.where(flat, acc, np.nan))
    write("StreamNetwork.tif", np.where(stream, 1.0, np.where(flat, 0.0, np.nan)))

    v_ic = ic_official[np.isfinite(ic_official)]
    pcts = np.percentile(v_ic, [1, 5, 50, 95, 99])
    v_all = ic_main[np.isfinite(ic_main)]
    stats = {
        "n": int(v_ic.size),
        "min": float(v_ic.min()),
        "p1": float(pcts[0]), "p5": float(pcts[1]), "median": float(pcts[2]),
        "p95": float(pcts[3]), "p99": float(pcts[4]),
        "max": float(v_ic.max()),
        "mean": float(v_ic.mean()),
        "std": float(v_ic.std()),
        "n_all": int(v_all.size),
        "min_all": float(v_all.min()),
        "median_all": float(np.median(v_all)),
        "max_all": float(v_all.max()),
        "stream_cells": int(stream.sum()),
        "valid_cells": int(valid.sum()),
        "seconds": time.time() - t0,
        "ic_path": os.path.join(out_dir, "IC_Cavalli2013.tif"),
    }
    log("\nIC 统计 (主结果, 含河道): n=%d, 范围 %.3f ~ %.3f, 中位数 %.3f" %
          (stats["n_all"], stats["min_all"], stats["max_all"], stats["median_all"]))
    log("IC 统计 (官方版, 非河道): n=%d" % stats["n"])
    log("  min %.3f  p1 %.3f  p5 %.3f  median %.3f  p95 %.3f  p99 %.3f  max %.3f  mean %.3f  std %.3f" %
          (stats["min"], stats["p1"], stats["p5"], stats["median"], stats["p95"],
           stats["p99"], stats["max"], stats["mean"], stats["std"]))
    log("总耗时 %.1f s" % stats["seconds"])
    return stats


def main():
    compute_ic(DEM_PATH, OUT_DIR)


if __name__ == "__main__":
    main()
