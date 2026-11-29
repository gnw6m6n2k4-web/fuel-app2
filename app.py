import io
import math
import heapq
import threading

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import Circle, Wedge, Polygon, Ellipse, Patch
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_dilation
from scipy.special import erf
import streamlit as st


# ============================================================
# ИССЛЕДОВАТЕЛЬСКИЙ ПРОТОТИП
# Не использовать для оперативных решений при реальной аварии.
#
# Поворот исходных координат:
# x_new = -y_old; y_new = x_old.
# Нос направлен влево; ветер направлен вправо, вдоль +x.
# ============================================================

RHO = 780.0
WIND = 1.0
H_SOURCE = 30.0
S_BASE = math.pi * 20.0 ** 2 / 2.0
M_BASE = 2500.0

MOLAR_MASS = 170.0
VAPOR_PRESSURE = 0.3
ETA = 7.7
W_EVAP = 1e-6 * ETA * math.sqrt(MOLAR_MASS) * VAPOR_PRESSURE

M_BURN_INF = 0.039
K_BETA = 3.5
HEAT_VALUE = 43.2e6
RADIANT_FRACTION = 0.15

POROSITY = 0.463
WATER_CONTENT = 0.232
FREE_POROSITY = POROSITY - WATER_CONTENT
SOIL_DENSITY = 1400.0

EF = {
    "CO2": 2.76,
    "CO": 0.03,
    "PM2.5": 0.10,
    "Углеводороды": 0.005,
    "NOx": 0.002,
    "SO2": 0.002,
    "H2O": 1.26,
}

SURFACES = {
    "Асфальтобетон": dict(burn=0.98, evap=0.015, soil=0.0, residue=0.005),
    "Поле — суглинок": dict(burn=0.60, evap=0.05, soil=0.25, residue=0.10),
}

# Условная геометрия, НЕ чертёж конкретного воздушного судна.
BODY = np.array([
    [-14, 0], [-13.2, -0.9], [-11.5, -1.65],
    [-9, -1.9], [8, -1.9], [12, -1.15], [14, 0],
    [12, 1.15], [8, 1.9], [-9, 1.9],
    [-11.5, 1.65], [-13.2, 0.9],
])
WING_TOP = np.array([[-3, 1.5], [4, 12], [7, 12], [4, 1.5]])
WING_BOTTOM = WING_TOP * [1, -1]
TAIL_TOP = np.array([[9, 1], [12.5, 5], [14, 5], [12, 0.6]])
TAIL_BOTTOM = TAIL_TOP * [1, -1]
PARTS = [BODY, WING_TOP, WING_BOTTOM, TAIL_TOP, TAIL_BOTTOM]

# Номера и координаты условны. Начало внешнего маршрута —
# в 4 м от продольной оси; движение из салона сюда не моделируется.
EXITS = {
    "Передний правый": (-9.0, 4.0),
    "Передний левый": (-9.0, -4.0),
    "Задний правый": (9.0, 4.0),
    "Задний левый": (9.0, -4.0),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


@st.cache_resource
def plotting_lock():
    return threading.RLock()


def number(text, name, low=None, high=None, positive=False):
    try:
        value = float(str(text).strip().replace(",", "."))
    except (ValueError, TypeError):
        raise ValueError(f"{name}: введите число.")
    if not math.isfinite(value):
        raise ValueError(f"{name}: требуется конечное число.")
    if positive and value <= 0:
        raise ValueError(f"{name}: значение должно быть больше нуля.")
    if low is not None and value < low:
        raise ValueError(f"{name}: минимум {low}.")
    if high is not None and value > high:
        raise ValueError(f"{name}: максимум {high}.")
    return value


def calculate(p):
    mass, radius = p["mass"], p["radius"]
    surface = SURFACES[p["surface"]]
    area = math.pi * radius ** 2 / (1 if p["shape"] == "Круг" else 2)
    warnings = []

    if p["mode"] == "Сценарный":
        t_base = M_BASE * surface["evap"] / (W_EVAP * S_BASE)
        t_evap = t_base * area / S_BASE
        requested = W_EVAP * area * t_evap
        soil = mass * surface["soil"]
        available = mass - soil
        evap = min(requested, available)
        burn = min(mass * surface["burn"], max(0.0, available - evap))
        residue = max(0.0, available - evap - burn)
        if requested > available:
            t_evap = evap / (W_EVAP * area)
            warnings.append("Испарение ограничено доступной массой топлива.")
    else:
        burn, evap, soil, residue = mass * np.array(p["custom"])
        t_evap = evap / (W_EVAP * area)

    masses = np.array([burn, evap, soil, residue])
    if np.any(masses < 0) or not math.isclose(
        float(masses.sum()), mass, rel_tol=1e-9, abs_tol=1e-6
    ):
        raise ValueError("Нарушен материальный баланс.")

    d_eq = math.sqrt(4 * area / math.pi)
    rate_area = M_BURN_INF * (1 - math.exp(-K_BETA * d_eq))
    burn_rate = rate_area * area if burn > 0 else 0.0
    fire_time = burn / burn_rate if burn_rate else 0.0
    power = burn_rate * HEAT_VALUE

    depth = depth_after = soil_volume = soil_mass = soil_c = 0.0
    if p["surface"] == "Поле — суглинок":
        denominator = RHO * area * FREE_POROSITY * p["k_fill"]
        if denominator > 0:
            depth = soil / denominator
            depth_after = (soil + residue) / denominator
            soil_volume = area * depth
            soil_mass = SOIL_DENSITY * soil_volume
            soil_c = soil / soil_mass * 1e6 if soil_mass > 0 else 0.0
            if depth_after > 0.1:
                warnings.append(
                    "Глубина после доинфильтрации превышает 0,1 м."
                )
        else:
            depth = None if soil > 0 else 0.0
            depth_after = None if soil + residue > 0 else 0.0
            soil_volume = soil_mass = soil_c = None if soil > 0 else 0.0
            if soil + residue > 0:
                warnings.append(
                    "k=0: положительная масса в грунте или предполагаемая "
                    "доинфильтрация несовместимы с нулевым заполнением пор. "
                    "Соответствующие глубины не определяются. "
                    "Исходный массовый баланс сохранён."
                )

    n_exits = len(p["exits"])
    fixed_time = 73.0 - 103 / (1.2 * 0.66 * 4)
    evac_time = fixed_time + 103 / (1.2 * 0.66 * n_exits) if n_exits else None

    if mass > 3954:
        warnings.append("Масса превышает принятое значение 3954 кг для одного бака.")
    if radius > 30:
        warnings.append(
            "Радиус разлива больше 30 м. Маска тепловой карты увеличена; "
            "это не подтверждает применимость точечного источника."
        )
    warnings.extend([
        "Доли баланса сценарные: совместная динамика процессов не рассчитывается.",
        "Предполагается горение всей площади пятна при положительной массе горения.",
        "Геометрия самолёта и выходов условная, не сертифицированная.",
        "Атмосферные карты — максимумы в разные моменты, не синхронный снимок.",
        "Время выхода рассчитано для 103 человек; очередь и внешний путь не связаны.",
    ])

    return dict(
        area=area,
        volume=mass / RHO,
        thickness=mass / RHO / area,
        masses=masses,
        absorbed_volume=soil / RHO,
        t_evap=t_evap,
        fire_time=fire_time,
        burn_rate=burn_rate,
        power_w=power,
        radiant_kw=power * RADIANT_FRACTION / 1000,
        emissions={k: v * burn for k, v in EF.items()},
        rates={k: v * burn_rate for k, v in EF.items()},
        depth=depth,
        depth_after=depth_after,
        soil_volume=soil_volume,
        soil_mass=soil_mass,
        soil_concentration=soil_c,
        evac_time=evac_time,
        heat_min_radius=max(30.0, radius),
        warnings=warnings,
    )


def concentration_max(downwind, crosswind, rate, duration):
    downwind, crosswind = np.broadcast_arrays(
        np.asarray(downwind, float), np.asarray(crosswind, float)
    )
    # При отсутствии источника нулевой вклад известен всюду.
    if rate == 0 or duration == 0:
        return np.zeros_like(downwind)
    x = np.maximum(downwind, 100.0)
    sy = 0.08 * x / np.sqrt(1 + 0.0001 * x)
    sz = 0.06 * x / np.sqrt(1 + 0.0015 * x)
    temporal = erf(WIND * duration / (2 * math.sqrt(2) * sy))
    c = (
        rate / (math.pi * WIND * sy * sz)
        * np.exp(-crosswind ** 2 / (2 * sy ** 2))
        * np.exp(-H_SOURCE ** 2 / (2 * sz ** 2))
        * temporal * 1e6
    )
    return np.where(downwind >= 100, c, np.nan)


def heat_field(x, y, r):
    distance = np.hypot(x, y)
    if r["radiant_kw"] == 0:
        return np.zeros_like(distance)
    values = r["radiant_kw"] / (4 * math.pi * np.maximum(distance, 1e-9) ** 2)
    return np.where(distance > r["heat_min_radius"], values, np.nan)


def spill_mask(x, y, p, margin=0):
    inside = np.hypot(x, y) <= p["radius"] + margin
    if p["shape"] == "Слева по борту":
        return inside & (y <= margin)
    if p["shape"] == "Справа по борту":
        return inside & (y >= -margin)
    return inside


def aircraft_mask(x, y):
    points = np.column_stack([x.ravel(), y.ravel()])
    mask = np.zeros(len(points), dtype=bool)
    for vertices in PARTS:
        closed = np.vstack([vertices, vertices[0]])
        mask |= Path(closed).contains_points(points)
    return mask.reshape(x.shape)


def add_aircraft(ax, exits=False):
    for vertices in PARTS[1:]:
        ax.add_patch(Polygon(
            vertices, facecolor="#b8c8db", edgecolor="#26364b",
            linewidth=1.0, zorder=8
        ))
    for cy in [-4.1, 4.1]:
        ax.add_patch(Ellipse(
            (0, cy), 4.2, 1.7, facecolor="#71859e",
            edgecolor="#26364b", zorder=9
        ))
    ax.add_patch(Polygon(
        BODY, facecolor="#eef4fb", edgecolor="#26364b",
        linewidth=1.2, zorder=10
    ))
    ax.plot([-12, -10.5], [0, 0], color="#457ea5", lw=3, zorder=11)
    ax.plot([-8, 8], [0, 0], color="#7397b7", lw=0.7, zorder=11)
    if exits:
        for name, (x, y) in EXITS.items():
            ax.plot(x, np.sign(y) * 1.9, "s", color="#167a65",
                    markersize=4, zorder=12)


def add_spill(ax, p, color="#efa834"):
    if p["shape"] == "Круг":
        patch = Circle((0, 0), p["radius"])
    elif p["shape"] == "Слева по борту":
        patch = Wedge((0, 0), p["radius"], 180, 360)
    else:
        patch = Wedge((0, 0), p["radius"], 0, 180)
    patch.set(facecolor=color, edgecolor="#bc7c14", alpha=0.45, zorder=3)
    ax.add_patch(patch)


def base_figure(title):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_title(title, pad=14, fontweight="bold")
    ax.set_xlabel("x, м; нос самолёта влево, ветер направлен вправо")
    ax.set_ylabel("y, м; поперечное направление")
    ax.grid(alpha=0.13)
    return fig, ax


def filled_field(fig, ax, x, y, values, label, cmap):
    finite = values[np.isfinite(values)]
    if finite.size == 0 or finite.max() <= 0:
        ax.text(0.5, 0.92, "Положительные значения отсутствуют",
                transform=ax.transAxes, ha="center")
        return
    levels = np.linspace(0, finite.max() * 1.000001, 11)
    contour = ax.contourf(x, y, np.ma.masked_invalid(values),
                          levels=levels, cmap=cmap)
    lines = ax.contour(x, y, np.ma.masked_invalid(values),
                       levels=levels[1:-1], colors="#39424d", linewidths=0.4)
    ax.clabel(lines, fontsize=7, fmt="%.2g")
    fig.colorbar(contour, ax=ax, label=label, shrink=0.8)


def read_extra_fields(file_bytes, x, y):
    """Полная прямоугольная сетка; без экстраполяции."""
    frame = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")
    columns = ["x_m", "y_m", "heat_kw_m2", "co_mg_m3", "pm25_mg_m3"]
    if not set(columns).issubset(frame.columns):
        raise ValueError("CSV: нужны столбцы " + ", ".join(columns))
    frame = frame[columns].apply(pd.to_numeric, errors="raise")
    if len(frame) > 200000:
        raise ValueError("CSV: не более 200000 строк.")
    if not np.isfinite(frame[["x_m", "y_m"]].to_numpy()).all():
        raise ValueError("CSV: координаты должны быть конечными.")
    if frame.duplicated(["x_m", "y_m"]).any():
        raise ValueError("CSV: повторяющиеся координаты.")
    xs = np.sort(frame.x_m.unique())
    ys = np.sort(frame.y_m.unique())
    if len(xs) < 2 or len(ys) < 2 or len(frame) != len(xs) * len(ys):
        raise ValueError("CSV: требуется полная прямоугольная сетка.")
    outputs = []
    points = np.column_stack([y.ravel(), x.ravel()])
    for name in columns[2:]:
        array = frame.pivot(index="y_m", columns="x_m", values=name)
        array = array.reindex(index=ys, columns=xs).to_numpy(float)
        if np.isinf(array).any() or np.any(array[np.isfinite(array)] < 0):
            raise ValueError("CSV: поля не могут быть отрицательными или бесконечными.")
        interpolator = RegularGridInterpolator(
            (ys, xs), array, bounds_error=False, fill_value=np.nan
        )
        outputs.append(interpolator(points).reshape(x.shape))
    return outputs


# ==================== ИЗМЕНЕНИЕ 1: НАЧАЛО ====================
def routing(p, r, file_bytes):
    """Многовариантный поиск маршрутов; исходные поля и формулы не меняются."""
    limit = max(200.0, p["goal_distance"] * 1.3, p["radius"] * 1.5)
    coords = np.linspace(-limit, limit, 401)
    x, y = np.meshgrid(coords, coords)
    h = coords[1] - coords[0]

    fields = [
        heat_field(x, y, r),
        concentration_max(x, y, r["rates"]["CO"], r["fire_time"]),
        concentration_max(x, y, r["rates"]["PM2.5"], r["fire_time"]),
    ]
    if file_bytes:
        extras = read_extra_fields(file_bytes, x, y)
        fields = [np.where(np.isfinite(a), a, b) for a, b in zip(fields, extras)]

    finite_fields = np.stack([np.isfinite(a) for a in fields], axis=0)
    available_count = finite_fields.sum(axis=0)
    no_data = available_count == 0
    partial = (available_count > 0) & (available_count < 3)
    complete = available_count == 3

    geometry = binary_dilation(aircraft_mask(x, y), iterations=1)
    spill = spill_mask(x, y, p, margin=math.sqrt(2) * h)
    hard_obstacles = geometry | spill
    known_exceedances = np.zeros_like(x, dtype=bool)
    index = np.full_like(x, np.nan, dtype=float)

    if p["thresholds"] is not None:
        thresholds = np.asarray(p["thresholds"], dtype=float)
        for field, finite, threshold in zip(fields, finite_fields, thresholds):
            known_exceedances |= finite & (field >= threshold)
        index[complete] = np.mean(np.stack([
            fields[k][complete] / thresholds[k] for k in range(3)
        ]), axis=0)

    connector_blocked = hard_obstacles | known_exceedances
    evaluated_blocked = connector_blocked | ~complete
    distance = np.hypot(x, y)
    ring = (distance >= p["goal_distance"]) & (distance <= p["goal_distance"] + 2*h)
    moves = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    directions = {
        "Против ветра": (-1.0, 0.0),
        "Поперёк ветра (+y)": (0.0, 1.0),
        "Поперёк ветра (−y)": (0.0, -1.0),
        "По ветру": (1.0, 0.0),
    }
    starts = {}
    for name in p["exits"]:
        sx, sy = EXITS[name]
        j = int(np.argmin(abs(coords - sx)))
        i = int(np.argmin(abs(coords - sy)))
        starts[name] = (i, j)

    rows, paths, initial_paths = [], {}, {}
    if not starts:
        rows.append({"Выход": "—", "Направление": "—",
                     "Статус": "Нет доступных аварийных выходов для построения маршрутов"})
    elif p["thresholds"] is None:
        for name in starts:
            rows.append({"Выход": name, "Направление": "—",
                         "Статус": "Не заданы пороговые значения; оценённые маршруты не строятся"})
    else:
        for name, start in starts.items():
            si, sj = start
            if hard_obstacles[start]:
                rows.append({"Выход": name, "Направление": "—",
                             "Статус": "Старт заблокирован геометрией самолёта или разливом"})
                continue
            if known_exceedances[start]:
                rows.append({"Выход": name, "Направление": "—",
                             "Статус": "Старт находится в ячейке с известным превышением порога"})
                continue

            # Ближайшая достижимая ячейка полной обеспеченности; пунктирный
            # участок остаётся явно неоценённым и не объявляется безопасным.
            dist0 = np.full(x.shape, np.inf)
            parent0 = {}
            dist0[start] = 0.0
            queue = [(0.0, si, sj)]
            entry = None
            while queue:
                d, i, j = heapq.heappop(queue)
                if d > dist0[i,j]: continue
                if complete[i,j]:
                    entry = (i,j); break
                for di,dj in moves:
                    ni,nj=i+di,j+dj
                    if not (0 <= ni < len(coords) and 0 <= nj < len(coords)): continue
                    if connector_blocked[ni,nj]: continue
                    if di and dj and (connector_blocked[i,nj] or connector_blocked[ni,j]): continue
                    nd=d+h*math.hypot(di,dj)
                    if nd < dist0[ni,nj]:
                        dist0[ni,nj]=nd; parent0[(ni,nj)]=(i,j)
                        heapq.heappush(queue,(nd,ni,nj))
            if entry is None:
                rows.append({"Выход":name,"Направление":"—",
                             "Статус":"Не найдено соединение с областью полной расчётной обеспеченности"})
                continue
            connector=[entry]
            while connector[-1] in parent0: connector.append(parent0[connector[-1]])
            connector.reverse(); connector=np.asarray(connector,dtype=int)
            initial_paths[name]=(coords[connector[:,1]],coords[connector[:,0]])
            initial_length=float(dist0[entry])

            found_for_exit = 0
            for direction_name, vector in directions.items():
                # Сектор цели определяется относительно начального выхода.
                dx = x - EXITS[name][0]; dy = y - EXITS[name][1]
                norm = np.hypot(dx,dy)
                projection = np.divide(dx*vector[0]+dy*vector[1], norm,
                                      out=np.zeros_like(dx), where=norm>0)
                directional_goals = ring & (projection >= 0.55) & ~evaluated_blocked
                if not directional_goals.any():
                    rows.append({"Выход":name,"Направление":direction_name,
                                 "Статус":"Нет целевых ячеек с полной расчётной обеспеченностью"})
                    continue
                costs=np.full(x.shape,np.inf); parent={}; costs[entry]=0.0
                q=[(0.0,entry[0],entry[1])]; goal=None
                while q:
                    cost,i,j=heapq.heappop(q)
                    if cost > costs[i,j]: continue
                    if directional_goals[i,j]: goal=(i,j); break
                    for di,dj in moves:
                        ni,nj=i+di,j+dj
                        if not (0 <= ni < len(coords) and 0 <= nj < len(coords)): continue
                        if evaluated_blocked[ni,nj]: continue
                        if di and dj and (evaluated_blocked[i,nj] or evaluated_blocked[ni,j]): continue
                        length=h*math.hypot(di,dj)
                        mean=(index[i,j]+index[ni,nj])/2
                        nc=cost+length*(1+p["penalty"]*mean)
                        if nc < costs[ni,nj]:
                            costs[ni,nj]=nc; parent[(ni,nj)]=(i,j)
                            heapq.heappush(q,(nc,ni,nj))
                if goal is None:
                    rows.append({"Выход":name,"Направление":direction_name,
                                 "Статус":"Допустимый оценённый маршрут до цели не найден",
                                 "Начальный участок, м (не оценён)":round(initial_length,2)})
                    continue
                cells=[goal]
                while cells[-1] != entry: cells.append(parent[cells[-1]])
                cells.reverse(); cells=np.asarray(cells,dtype=int)
                px,py=coords[cells[:,1]],coords[cells[:,0]]
                seg=np.hypot(np.diff(px),np.diff(py))
                vals=index[cells[:,0],cells[:,1]]
                integral=float(np.sum(seg*(vals[:-1]+vals[1:])/2))
                length=float(seg.sum()); objective=length+p["penalty"]*integral
                key=f"{name} | {direction_name}"
                paths[key]=(px,py); found_for_exit += 1
                rows.append({"Выход":name,"Направление":direction_name,
                             "Статус":"Оценённый кандидат найден; проверены все три фактора на оценённом участке",
                             "Начальный участок, м (не оценён)":round(initial_length,2),
                             "Длина оценённого участка, м":round(length,2),
                             "Интеграл I ds, м":round(integral,2),"J, м":round(objective,2)})
            if found_for_exit == 0:
                pass

    return dict(coords=coords,x=x,y=y,index=index,no_data=no_data,partial=partial,
                complete=complete,unknown=no_data,known_exceedances=known_exceedances,
                blocked=evaluated_blocked,goals=ring & ~evaluated_blocked,
                initial_paths=initial_paths,paths=paths,table=pd.DataFrame(rows),step=h)
# ===================== ИЗМЕНЕНИЕ 1: КОНЕЦ =====================


def figures(p, r, route):
    output = []

    fig, ax = base_figure("1. Тепловой поток")
    limit = max(300.0, p["radius"] * 1.5)
    values = np.linspace(-limit, limit, 401)
    x, y = np.meshgrid(values, values)
    filled_field(fig, ax, x, y, heat_field(x, y, r), "кВт/м²", "YlOrRd")
    if r["radiant_kw"] > 0:
        ax.add_patch(Circle(
            (0, 0), r["heat_min_radius"], facecolor="#e1e4e8",
            edgecolor="#777777", hatch="//", zorder=4
        ))
    add_aircraft(ax)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    output.append(fig)

    # ============================================================
   # ИЗМЕНЕНИЕ 1: НАЧАЛО
   # Автоматическое расширение области карт CO и PM2.5.
   # Цель: не обрезать внешние изолинии границами графика.
   # Физические формулы и исходные расчётные поля не изменяются.
   # ============================================================

   # Начальная область отображения — прежняя.
   grid_step = 10.0

   initial_x_max = 3000.0
   initial_y_max = 600.0

   # Максимальные границы автоматического расширения.
   max_x_max = 12000.0
   max_y_max = 6000.0

   for k, substance in enumerate(["CO", "PM2.5"], start=2):

      fig, ax = base_figure(
         f"{k}. Максимумы концентрации {substance}"
      )

      # Начальные границы карты.
      x_max_plot = initial_x_max
      y_max_plot = initial_y_max

      # Формируем расчётную сетку.
      downwind = np.arange(
         100.0,
         x_max_plot + grid_step,
         grid_step
      )

      crosswind = np.arange(
         -y_max_plot,
         y_max_plot + grid_step,
         grid_step
      )

      x, y = np.meshgrid(downwind, crosswind)

      field = concentration_max(
         x,
         y,
         r["rates"][substance],
         r["fire_time"]
      )

      # Сохраняем прежний способ сопоставления сценариев.
      if p["mode"] == "Сценарный":

         other = dict(p)

         other["surface"] = next(
            s for s in SURFACES
            if s != p["surface"]
         )

         other_result = calculate(other)

         other_field = concentration_max(
            x,
            y,
            other_result["rates"][substance],
            other_result["fire_time"]
         )

         scale_max = max(
            float(np.nanmax(field)),
            float(np.nanmax(other_field))
         )

      else:
         scale_max = float(np.nanmax(field))

      # Если положительные значения существуют,
      # определяем уровни изолиний.
      if scale_max > 0 and float(np.nanmax(field)) > 0:

         fractions = np.array([
            0.01,
            0.025,
            0.05,
            0.1,
            0.25,
            0.5,
            0.75,
            0.9,
            1.000001
         ])

         levels = fractions * scale_max

         # Автоматически расширяем карту, если внешняя
         # изолиния достигает границ области отображения.
         while True:

            # Проверяем значения на трёх внешних границах:
            # справа, сверху и снизу.
            # Граница x = 100 м не расширяется:
            # это начало области, для которой модель
            # определяет концентрации.
            edge_values = np.concatenate([
               field[:, -1],
               field[0, :],
               field[-1, :]
            ])

            edge_max = float(np.nanmax(edge_values))

            # Если на внешних границах значения ниже
            # минимального уровня изолиний, расширение
            # больше не требуется.
            if edge_max < levels[0]:
               break

            # Проверяем, достигнуты ли предельные размеры.
            if (
               x_max_plot >= max_x_max
               and y_max_plot >= max_y_max
            ):
               break

            # Увеличиваем область отображения.
            x_max_plot = min(
               x_max_plot * 1.5,
               max_x_max
            )

            y_max_plot = min(
               y_max_plot * 1.5,
               max_y_max
            )

            # Перестраиваем сетку на увеличенной области.
            downwind = np.arange(
               100.0,
               x_max_plot + grid_step,
               grid_step
            )

            crosswind = np.arange(
               -y_max_plot,
               y_max_plot + grid_step,
               grid_step
            )

            x, y = np.meshgrid(
               downwind,
               crosswind
            )

            # Повторно вычисляем поле на новой сетке
            # по исходной формуле concentration_max().
            field = concentration_max(
               x,
               y,
               r["rates"][substance],
               r["fire_time"]
            )

         # Повторная проверка внешней границы после расширения.
         edge_values = np.concatenate([
            field[:, -1],
            field[0, :],
            field[-1, :]
         ])

         edge_max = float(np.nanmax(edge_values))

         # Если даже максимальная область отображения
         # не вместила внешнюю изолинию, сообщаем об этом.
         contour_clipped = edge_max >= levels[0]

         # Заливка карты концентраций.
         fill = ax.contourf(
            x,
            y,
            np.ma.masked_invalid(field),
            levels=levels,
            cmap="inferno_r"
         )

         fig.colorbar(
            fill,
            ax=ax,
            label="мг/м³",
            shrink=0.8
         )

         # Построение изолиний.
         visible = levels[
            (levels > np.nanmin(field))
            & (levels < np.nanmax(field))
         ]

         if len(visible):

            lines = ax.contour(
               x,
               y,
               np.ma.masked_invalid(field),
               levels=visible,
               colors="#333333",
               linewidths=0.5
            )

            ax.clabel(
               lines,
               fmt="%.2g",
               fontsize=7
            )

         # Отмечаем максимум концентрации.
         maximum = np.unravel_index(
            np.nanargmax(field),
            field.shape
         )

         ax.plot(
            x[maximum],
            y[maximum],
            "o",
            color="#3096ff",
            ms=4
         )

         # Предупреждение, если достигнут предел расширения.
         if contour_clipped:

            ax.text(
               0.99,
               0.02,
               "Внешняя изолиния достигает предела области "
               "отображения.\nТребуется дополнительное расширение области.",
               transform=ax.transAxes,
               ha="right",
               va="bottom",
               fontsize=8,
               color="#a00000",
               bbox=dict(
                  facecolor="white",
                  edgecolor="#a00000",
                  alpha=0.9,
                  boxstyle="round,pad=0.35"
               )
            )

      else:

         ax.text(
            0.5,
            0.8,
            "Положительные значения отсутствуют",
            transform=ax.transAxes,
            ha="center"
         )

      # Обозначаем область, для которой концентрации
      # не определены исходной моделью.
      ax.axvspan(
         0,
         100,
         color="#d9dde3",
         alpha=0.7,
         zorder=2
      )

      ax.axvline(
         100,
         color="#555555",
         linestyle="--",
         linewidth=0.9,
         zorder=4
      )

      add_aircraft(ax)

      # Используем фактически расширенные границы.
      ax.set(
         xlim=(0, x_max_plot),
         ylim=(-y_max_plot, y_max_plot)
      )

      output.append(fig)

   # ============================================================
   # ИЗМЕНЕНИЕ 1: КОНЕЦ
   # ============================================================

    fig, ax = base_figure("4. Геометрия разлива и поверхностный остаток")
    add_spill(ax, p)
    add_aircraft(ax, exits=True)
    extent = max(30, p["radius"] * 1.3)
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal")
    ax.text(
        0.02, 0.02,
        f"Остаток: {r['masses'][3] / r['area']:.3f} кг/м²\n"
        "Распределение внутри пятна принято равномерным.",
        transform=ax.transAxes, fontsize=9
    )
    output.append(fig)

    fig, ax = base_figure("5. Предпочтительные внешние маршруты")
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D

    x, y = route["x"], route["y"]

    no_data_color = "#d9dee8"
    partial_color = "#f2d59b"
    complete_color = "#c8e3d2"
    exceedance_color = "#d84a4a"

    def paint_mask(mask, color, zorder, alpha=1.0):
        if mask.any():
            layer = np.ma.masked_where(~mask, np.ones_like(x))
            ax.pcolormesh(
                x,
                y,
                layer,
                cmap=ListedColormap([color]),
                vmin=0,
                vmax=1,
                shading="auto",
                alpha=alpha,
                zorder=zorder,
            )

    # Несовпадающие классы обеспеченности расчётными данными.
    paint_mask(route["complete"], complete_color, zorder=1)
    paint_mask(route["partial"], partial_color, zorder=2)
    paint_mask(route["no_data"], no_data_color, zorder=3)

    # Сохраняем отображение разлива; превышения показываем отдельным слоем.
    add_spill(ax, p)
    paint_mask(
        route["known_exceedances"],
        exceedance_color,
        zorder=5,
        alpha=0.82,
    )

    if route["goals"].any():
        ax.contour(
            x,
            y,
            route["goals"].astype(float),
            levels=[0.5],
            colors="#147a50",
            linewidths=0.8,
            zorder=6,
        )

    add_aircraft(ax, exits=True)

    # ИЗМЕНЕНИЕ 3: предпочтительный кандидат выбирается среди всех направлений.
    successful = route["table"].loc[
        route["table"]["Статус"].str.startswith("Оценённый кандидат найден")
    ]
    best_name = None
    if not successful.empty:
        best_name = successful.loc[
            successful["J, м"].astype(float).idxmin(),
            "Выход",
        ] + " | " + successful.loc[
            successful["J, м"].astype(float).idxmin(),
            "Направление",
        ]

    # ИЗМЕНЕНИЕ 3: все найденные кандидаты отображаются отдельно.
    # Пунктир — только геометрическое соединение; индекс опасности
    # и безопасность на этом участке не оцениваются.
    for name, (initial_x, initial_y) in route["initial_paths"].items():
        ax.plot(
            initial_x,
            initial_y,
            color="#30343b",
            linewidth=2.0,
            linestyle=":",
            marker="o",
            markersize=2.5,
            zorder=13,
        )

    # Оценённые продолжения. Предпочтительное выделяется толщиной и цветом.
    for name, (path_x, path_y) in route["paths"].items():
        preferred = name == best_name
        color = "#087f6b" if preferred else "#276bba"
        linewidth = 3.2 if preferred else 1.8

        ax.plot(
            path_x,
            path_y,
            color=color,
            linewidth=linewidth,
            zorder=15,
        )

        if len(path_x) > 1:
            k = max(0, min(len(path_x) - 2, len(path_x) // 2))
            ax.annotate(
                "",
                xy=(path_x[k + 1], path_y[k + 1]),
                xytext=(path_x[k], path_y[k]),
                arrowprops=dict(
                    arrowstyle="->",
                    color=color,
                    linewidth=linewidth,
                ),
                zorder=16,
            )

    for name, (sx, sy) in EXITS.items():
        active = name in p["exits"]
        ax.plot(
            sx,
            sy,
            "o" if active else "x",
            color="#087f6b" if active else "#b33c43",
            markersize=5,
            zorder=17,
        )

    # Если соединение или оценённое продолжение не найдены, причина
    # показывается непосредственно на карте и остаётся в таблице.
    status_rows = route["table"].loc[
        ~route["table"]["Статус"].str.startswith("Оценённый кандидат найден")
    ]
    if not status_rows.empty:
        status_text = "Статус маршрутов:\n" + "\n".join(
            f"{row['Выход']}: {row['Статус']}"
            for _, row in status_rows.iterrows()
        )
        ax.text(
            0.01,
            0.91,
            status_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox=dict(
                facecolor="white",
                edgecolor="#8b929b",
                alpha=0.88,
                boxstyle="round,pad=0.35",
            ),
            zorder=20,
        )

    ax.text(
        0.01,
        0.99,
        "Начальный участок пунктиром: опасность не оценена,\n"
        "безопасность не подтверждена",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox=dict(
            facecolor="white",
            edgecolor="#8b929b",
            alpha=0.9,
            boxstyle="round,pad=0.35",
        ),
        zorder=20,
    )

    limit = route["coords"][-1]
    ax.annotate(
        "Ветер 1 м/с",
        xy=(0.9, 0.9),
        xytext=(0.75, 0.9),
        xycoords="axes fraction",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#315a80"),
    )
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")

    legend_handles = [
        Patch(
            facecolor=no_data_color,
            label="Область неопределённости: расчётных данных нет",
        ),
        Patch(
            facecolor=partial_color,
            label="Область частичной расчётной обеспеченности",
        ),
        Patch(
            facecolor=complete_color,
            label="Полная расчётная обеспеченность",
        ),
        Patch(
            facecolor=exceedance_color,
            label="Известное превышение порога",
        ),
        Patch(
            facecolor="#efa834",
            edgecolor="#bc7c14",
            alpha=0.65,
            label="Разлив топлива",
        ),
        Patch(
            facecolor="#b8c8db",
            edgecolor="#26364b",
            label="Самолёт",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            color="#087f6b",
            label="Активный аварийный выход",
        ),
        Line2D(
            [],
            [],
            color="#30343b",
            linewidth=2.0,
            linestyle=":",
            label=(
                "Начальный участок пунктиром: опасность не оценена, "
                "безопасность не подтверждена"
            ),
        ),
        Line2D(
            [],
            [],
            color="#276bba",
            linewidth=1.8,
            label="Оценённый кандидат",
        ),
        Line2D(
            [],
            [],
            color="#087f6b",
            linewidth=3.2,
            label="Предпочтительное оценённое продолжение",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        fontsize=6.5,
        ncol=2,
        framealpha=0.95,
    )
    output.append(fig)
    

    for fig in output:
        fig.tight_layout()
    return output


def reference_tests():
    rows = []
    tests = [
        (100.0, 100.0822),
        (1500 / (0.039 * S_BASE), 75.5145),
    ]
    for duration, reference in tests:
        value = float(concentration_max(400, 0, 0.735, duration))
        error = abs(value - reference) / reference * 100
        rows.append({
            "Длительность, с": duration,
            "Получено, мг/м³": value,
            "Эталон исходника": reference,
            "Отклонение, %": error,
        })
    return pd.DataFrame(rows)


def formatted(value, digits=3):
    return "не определяется" if value is None else f"{value:.{digits}f}"


# ===================== ИНТЕРФЕЙС =====================

st.set_page_config(
    page_title="Топливо · исследовательская модель",
    page_icon="✈",
    layout="centered",
)

st.markdown("""
<style>
.stApp {background: #f5f7fb;}
.block-container {max-width: 1050px; padding-top: 2rem;}
h1, h2, h3 {color: #20344d;}
div[data-testid="stMetric"] {
    background: white; border: 1px solid #dde5ef;
    border-radius: 16px; padding: 16px;
}
div[data-testid="stForm"] {
    background: white; border: 1px solid #dde5ef;
    border-radius: 18px;
}
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
}
@media (max-width: 640px) {
    .block-container {padding: 1rem;}
    h1 {font-size: 1.8rem;}
}
</style>
""", unsafe_allow_html=True)

st.title("Разлив топлива: сценарная модель")
st.caption(
    "Материальный баланс · воздействие · грунт · эвакуация. "
    "Ветер 1 м/с слева направо, температура 15 °C, высота источника дыма 30 м."
)
st.warning("Исследовательский прототип. Не является инструкцией при реальной аварии.")

surface = st.selectbox("Поверхность", list(SURFACES))
mode = st.selectbox("Режим материального баланса",
                    ["Сценарный", "Пользовательские доли"])

# ==================== ИЗМЕНЕНИЕ 2: НАЧАЛО ====================
wind_assumption = st.checkbox(
    "Сценарное допущение: основная масса загрязнений переносится по ветру",
    value=True,
    help=("Концентрации CO и PM2.5 рассчитаны только для подветренной области. "
          "За её пределами значения не определены моделью; это не означает нулевую концентрацию или доказанную безопасность.")
)
st.info("Расчёт концентраций выполняется для подветренной области. За её пределами значения не определены расчётной моделью.")
# ===================== ИЗМЕНЕНИЕ 2: КОНЕЦ =====================

with st.form("parameters"):
    st.subheader("Исходный сценарий")
    mass_text = st.text_input("Масса топлива, кг", "2500")
    radius_text = st.text_input("Радиус пятна, м", "20")
    shape = st.selectbox(
        "Форма разлива",
        ["Справа по борту", "Слева по борту", "Круг"],
        help="После поворота: правый борт сверху, левый снизу."
    )
    selected_exits = st.multiselect(
        "Доступные выходы", list(EXITS), default=list(EXITS)
    )

    k_text = "1"
    if surface == "Поле — суглинок":
        k_text = st.text_input(
            "Степень заполнения свободных пор, 0–1", "1",
            help=(
                "Дробные значения разрешены. Это коэффициент заполнения, "
                "а не общая пористость. Свободная пористость модели: 0,231."
            )
        )

    custom_text = None
    if mode == "Пользовательские доли":
        st.subheader("Доли массы: сумма 100 %")
        defaults = SURFACES[surface]
        custom_text = [
            st.text_input("Сгорело, %", str(defaults["burn"] * 100)),
            st.text_input("Испарилось, %", str(defaults["evap"] * 100)),
        ]
        soil_text = (
            st.text_input("Впиталось, %", str(defaults["soil"] * 100))
            if surface == "Поле — суглинок" else "0"
        )
        custom_text.extend([
            soil_text,
            st.text_input("Остаток, %", str(defaults["residue"] * 100)),
        ])

    with st.expander("Пятая карта: критерий и дополнительные поля"):
        st.write(
            "Пороговые значения задаются исследователем с обоснованием. "
            "Пустые поля не подменяются нормативами. "
            "Все три фактора имеют равные веса; нормирование — на эти пороги."
        )
        q_text = st.text_input("Порог теплового потока, кВт/м²", "")
        co_text = st.text_input("Порог CO, мг/м³", "")
        pm_text = st.text_input("Порог PM2.5, мг/м³", "")
        source = st.text_input("Источник или обоснование порогов", "")
        penalty_text = st.text_input("Коэффициент штрафа λ ≥ 0", "10")
        goal_text = st.text_input("Минимальное удаление целевой области, м", "150")
        st.caption(
            "Цель — допустимые ячейки кольца на заданном удалении, "
            "не просто граница карты. Разлив исключается из прохода. "
            "Размер сетки: 401 × 401; шаг зависит от размера области."
        )
        upload = st.file_uploader(
            "Дополнительные поля для ближней зоны, CSV",
            type=["csv"],
            help=(
                "Столбцы: x_m,y_m,heat_kw_m2,co_mg_m3,pm25_mg_m3. "
                "Полная прямоугольная сетка, координаты новой системы. "
                "CSV дополняет только неизвестные значения исходной модели."
            ),
        )
        accepted = st.checkbox(
            "Для загружаемых полей проверены единицы, координаты "
            "и совместимость с огибающей максимумов",
            value=False,
        )

    submitted = st.form_submit_button("Выполнить расчёт", type="primary")

if submitted:
    # Не оставляем на экране старые результаты при ошибочном новом вводе.
    st.session_state.pop("calculation", None)
    try:
        p = dict(
            surface=surface,
            mode=mode,
            mass=number(mass_text, "Масса", positive=True),
            radius=number(radius_text, "Радиус", positive=True),
            shape=shape,
            exits=selected_exits,
            wind_assumption=wind_assumption,
            k_fill=number(k_text, "Заполнение пор", 0, 1),
            penalty=number(penalty_text, "λ", low=0),
            goal_distance=number(goal_text, "Удаление цели", positive=True),
            thresholds=None,
            threshold_source=source.strip(),
        )
        if custom_text is not None:
            fractions = [
                number(value, "Доля массы", 0, 100) for value in custom_text
            ]
            if not math.isclose(sum(fractions), 100, abs_tol=1e-6):
                raise ValueError("Пользовательские доли должны давать 100 %.")
            p["custom"] = np.array(fractions) / 100

        threshold_texts = [q_text.strip(), co_text.strip(), pm_text.strip()]
        if any(threshold_texts):
            if not all(threshold_texts):
                raise ValueError("Для маршрутов заполните все три порога.")
            if not source.strip():
                raise ValueError("Укажите источник или обоснование порогов.")
            p["thresholds"] = [
                number(value, name, positive=True)
                for value, name in zip(
                    threshold_texts, ["Порог тепла", "Порог CO", "Порог PM2.5"]
                )
            ]

        file_bytes = upload.getvalue() if upload is not None else None
        if file_bytes and not accepted:
            raise ValueError("Подтвердите проверку дополнительных полей.")
        if file_bytes and len(file_bytes) > 20 * 1024 * 1024:
            raise ValueError("CSV должен быть не больше 20 МБ.")

        with st.spinner("Рассчитываем баланс, поля и маршруты…"):
            r = calculate(p)
            route = routing(p, r, file_bytes)
        st.session_state["calculation"] = (p, r, route)

    except (ValueError, OverflowError, FloatingPointError) as exc:
        st.error(str(exc))

if "calculation" not in st.session_state:
    st.info("Заполните параметры и нажмите «Выполнить расчёт».")
    st.stop()

p, r, route = st.session_state["calculation"]

st.success("Расчёт завершён")
st.caption(
    f"Результаты последнего расчёта: {p['surface']}; "
    f"{p['mass']:g} кг; радиус {p['radius']:g} м. "
    "Изменения полей применяются после повторного нажатия кнопки."
)

st.subheader("Ключевые результаты")
a, b = st.columns(2)
a.metric("Начальная толщина разлива", f"{r['thickness'] * 1000:.3f} мм")
b.metric("Объём впитавшегося топлива", f"{r['absorbed_volume']:.3f} м³")
a, b = st.columns(2)
a.metric("Площадь разлива", f"{r['area']:.2f} м²")
b.metric(
    "Расчётное время выхода",
    "нет доступных выходов" if r["evac_time"] is None
    else f"{r['evac_time']:.1f} с"
)
st.caption(
    "Время выхода: исходная оценка пропускной способности для 103 человек. "
    "Внешние маршруты, очереди и условия выживания в неё не включены."
)

if p["surface"] == "Поле — суглинок":
    st.subheader("Показатели грунта")
    a, b = st.columns(2)
    a.metric(
        "Глубина пропитки",
        "не определяется" if r["depth"] is None
        else f"{r['depth'] * 1000:.3f} мм"
    )
    b.metric("Объём загрязнённого грунта",
             f"{formatted(r['soil_volume'])} м³")

st.subheader("Материальный баланс")
balance = pd.DataFrame({
    "Составляющая": ["Сгорело", "Испарилось", "В грунте", "Остаток"],
    "Масса, кг": r["masses"],
    "Доля, %": 100 * r["masses"] / p["mass"],
})
st.dataframe(balance, hide_index=True, use_container_width=True)

st.subheader("Пять карт")
st.caption(
    "Нос самолёта направлен влево; ветер направлен слева направо, вдоль +x."
)

tabs = st.tabs(["Тепло", "CO", "PM2.5", "Остаток", "Маршруты"])
with plotting_lock():
    all_figures = figures(p, r, route)
    for i, (tab, fig) in enumerate(zip(tabs, all_figures), start=1):
        with tab:
            st.pyplot(fig)
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
            st.download_button(
                "Скачать эту карту PNG",
                buffer.getvalue(),
                file_name=f"map_{i}.png",
                mime="image/png",
                key=f"download_map_{i}",
            )
        plt.close(fig)

st.subheader("Предпочтительные внешние маршруты")
st.latex(r"J(R)=L(R)+\lambda\int_R I(x,y)\,ds")
st.latex(
    r"I(x,y)=\frac{1}{3}\left("
    r"\frac{q}{q_{\rm lim}}+"
    r"\frac{C_{\rm CO}}{C_{\rm CO,lim}}+"
    r"\frac{C_{\rm PM2.5}}{C_{\rm PM2.5,lim}}\right)"
)
st.dataframe(route["table"], hide_index=True, use_container_width=True)
st.caption(
    f"Шаг сетки: {route['step']:.2f} м. "
    "Длина и стоимость J относятся только к оценённому участку, "
    "начинающемуся в ближайшей достижимой ячейке полной расчётной "
    "обеспеченности. Начальный пунктирный участок не включён в оценку: "
    "опасность на нём не оценена, безопасность не подтверждена. "
    "Оптимальность — на данной сетке. Огибающая максимумов не является "
    "синхронным полем или прогнозом движения."
)
if p["threshold_source"]:
    st.write("Обоснование порогов:", p["threshold_source"])
if not route["paths"]:
    st.warning(
        "Оценённые кандидаты маршрутов не построены: смотрите причины в таблице. "
        "Пунктирное соединение, если оно показано, не является оценённым "
        "и не подтверждает безопасность. Неизвестные значения не "
        "принимаются равными нулю."
    )

with st.expander("Подробные численные результаты"):
    st.write({
        "Объём исходного топлива, м³": r["volume"],
        "Время испарения, мин": r["t_evap"] / 60,
        "Продолжительность горения, с": r["fire_time"],
        "Тепловая мощность, МВт": r["power_w"] / 1e6,
        "Глубина после доинфильтрации, м": r["depth_after"],
        "Масса загрязнённого грунта, кг": r["soil_mass"],
        "Концентрация в грунте, мг/кг": r["soil_concentration"],
    })
    st.dataframe(pd.DataFrame({
        "Вещество": list(r["emissions"]),
        "Масса выброса, кг": list(r["emissions"].values()),
    }), hide_index=True)
    st.write("Сопоставление с контрольными числами исходного кода:")
    st.dataframe(reference_tests(), hide_index=True)

with st.expander("Допущения и ограничения", expanded=True):
    for warning in r["warnings"]:
        st.write("• " + warning)
    st.write(
        "• При горении ближняя зона требует дополнительных данных. "
        "Поля CSV должны быть обоснованы отдельно."
    )
    st.write(
        "• Доступность выхода задаётся пользователем. Распределение "
        "пассажиров, ширина внешних потоков и взаимодействие людей не моделируются."
    )
    st.write(
        "• Буферизация сетки консервативна, но не заменяет исследование "
        "сходимости и проверку препятствий мельче шага сетки."
    )
    st.write(
        "• Метод не гарантирует безопасность и не предназначен "
        "для управления эвакуацией."
    )

xs = np.linspace(100, 3000, 581)
profile = pd.DataFrame({
    "downwind_m": xs,
    "CO_mg_m3": concentration_max(xs, 0, r["rates"]["CO"], r["fire_time"]),
    "PM25_mg_m3": concentration_max(xs, 0, r["rates"]["PM2.5"], r["fire_time"]),
})
st.download_button(
    "Скачать численные результаты CSV",
    (
        balance.to_csv(index=False, sep=";")
        + "\n"
        + route["table"].to_csv(index=False, sep=";")
        + "\n"
        + profile.to_csv(index=False, sep=";")
    ).encode("utf-8-sig"),
    file_name="calculation_results.csv",
    mime="text/csv",
)