"""
Перед запуском установите библиотеки:
python -m pip install numpy matplotlib sympy scikit-learn
"""

import os
import numpy as np

# Быстрый режим: графики сохраняются в PNG, но окна не открываются.
# Это сильно снижает нагрузку на процессор в PyCharm.
SHOW_PLOTS = False

if not SHOW_PLOTS:
    import matplotlib
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import sympy as sp
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# ============================================================
# ОБЩИЕ НАСТРОЙКИ
# ============================================================
SAVE_PLOTS = True
RESULTS_DIR = "results_variant9"

if SAVE_PLOTS:
    os.makedirs(RESULTS_DIR, exist_ok=True)

# Чтобы случайные данные при каждом запуске были одинаковыми.
# Так преподаватель будет видеть те же числа и графики.
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)


def save_current_figure(filename: str) -> None:
    """Сохраняет текущий график в папку results_variant9."""
    if SAVE_PLOTS:
        path = os.path.join(RESULTS_DIR, filename)
        plt.savefig(path, dpi=120, bbox_inches="tight")

    # В быстром режиме закрываем фигуру сразу после сохранения,
    # чтобы PyCharm не держал много тяжелых окон с графиками.
    if not SHOW_PLOTS:
        plt.close()


# ============================================================
# ЧАСТЬ 1. ФУНКЦИЯ ДВУХ ПЕРЕМЕННЫХ
# Вариант 9:
# f(x, y) = e^x + e^y + y*cos(x) + y^2
# ============================================================

def f_value(x, y):
    """Значение функции f(x, y). Работает и для чисел, и для numpy-массивов."""
    return np.exp(x) + np.exp(y) + y * np.cos(x) + y ** 2


def df_dx(x, y):
    """Частная производная по x: df/dx = e^x - y*sin(x)."""
    return np.exp(x) - y * np.sin(x)


def df_dy(x, y):
    """Частная производная по y: df/dy = e^y + cos(x) + 2y."""
    return np.exp(y) + np.cos(x) + 2 * y


def gradient(x, y):
    """Вектор градиента функции f(x, y)."""
    return np.array([df_dx(x, y), df_dy(x, y)], dtype=float)


print("=" * 70)
print("ЛАБОРАТОРНАЯ РАБОТА №1. ВАРИАНТ 9")
print("=" * 70)
print("\nЧАСТЬ 1")
print("Функция: f(x, y) = e^x + e^y + y*cos(x) + y^2")


# ------------------------------------------------------------
# 1. Символьное нахождение частных производных через sympy
# ------------------------------------------------------------
x_sym, y_sym = sp.symbols("x y")
f_sym = sp.exp(x_sym) + sp.exp(y_sym) + y_sym * sp.cos(x_sym) + y_sym ** 2

df_dx_sym = sp.diff(f_sym, x_sym)
df_dy_sym = sp.diff(f_sym, y_sym)

grad_sym = sp.Matrix([df_dx_sym, df_dy_sym])
antigrad_sym = -grad_sym

print("\n1) Частные производные, найденные с помощью sympy.diff:")
print(f"df/dx = {df_dx_sym}")
print(f"df/dy = {df_dy_sym}")
print("\nВектор градиента:")
print(f"grad f = {grad_sym}")
print("\nВектор антиградиента:")
print(f"-grad f = {antigrad_sym}")


# ------------------------------------------------------------
# 2. График поверхности функции
# ------------------------------------------------------------
x_grid = np.linspace(-8, 2, 80)
y_grid = np.linspace(-2, 1.2, 80)
X, Y = np.meshgrid(x_grid, y_grid)
Z = f_value(X, Y)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=True, alpha=0.95)
ax.set_title("Поверхность функции f(x, y) = e^x + e^y + y cos(x) + y^2")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("f(x, y)")
save_current_figure("01_surface_function.png")


# ------------------------------------------------------------
# 3. Линии уровня функции
# ------------------------------------------------------------
plt.figure(figsize=(9, 7))
contours = plt.contour(X, Y, Z, levels=20)
plt.clabel(contours, inline=True, fontsize=8)
plt.title("Линии уровня функции f(x, y)")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
save_current_figure("02_contour_lines.png")


# ------------------------------------------------------------
# 4. Сечения графика плоскостями x = const и y = const
#    и касательные к этим сечениям
# ------------------------------------------------------------
plt.figure(figsize=(14, 6))

# Сечения x = const. Тогда рассматриваем z(y) = f(x0, y).
plt.subplot(1, 2, 1)
y_section = np.linspace(-2, 1.2, 400)
x_constants = [-6.0, -3.0, 0.0]
y_tangent_point = -0.5

for x0 in x_constants:
    z_section = f_value(x0, y_section)
    z0 = f_value(x0, y_tangent_point)
    slope = df_dy(x0, y_tangent_point)
    tangent = z0 + slope * (y_section - y_tangent_point)

    plt.plot(y_section, z_section, label=f"x = {x0}")
    plt.plot(y_section, tangent, "--", label=f"касательная, x={x0}")
    plt.scatter([y_tangent_point], [z0], s=35)

plt.title("Сечения плоскостями x = const")
plt.xlabel("y")
plt.ylabel("z = f(x0, y)")
plt.grid(True)
plt.legend(fontsize=8)

# Сечения y = const. Тогда рассматриваем z(x) = f(x, y0).
plt.subplot(1, 2, 2)
x_section = np.linspace(-8, 2, 500)
y_constants = [-1.0, -0.5, 0.5]
x_tangent_point = -5.0

for y0 in y_constants:
    z_section = f_value(x_section, y0)
    z0 = f_value(x_tangent_point, y0)
    slope = df_dx(x_tangent_point, y0)
    tangent = z0 + slope * (x_section - x_tangent_point)

    plt.plot(x_section, z_section, label=f"y = {y0}")
    plt.plot(x_section, tangent, "--", label=f"касательная, y={y0}")
    plt.scatter([x_tangent_point], [z0], s=35)

plt.title("Сечения плоскостями y = const")
plt.xlabel("x")
plt.ylabel("z = f(x, y0)")
plt.grid(True)
plt.legend(fontsize=8)

plt.tight_layout()
save_current_figure("03_sections_and_tangents.png")


# ------------------------------------------------------------
# 5. Градиент и антиградиент на графике линий уровня
# ------------------------------------------------------------
point_for_vectors = np.array([-5.0, -0.5])
g = gradient(point_for_vectors[0], point_for_vectors[1])
g_norm = np.linalg.norm(g)

if g_norm != 0:
    g_unit = g / g_norm
else:
    g_unit = g

plt.figure(figsize=(9, 7))
contours = plt.contour(X, Y, Z, levels=20)
plt.clabel(contours, inline=True, fontsize=8)
plt.scatter(point_for_vectors[0], point_for_vectors[1], s=80, label="выбранная точка")

# Красная стрелка — градиент, синяя — антиградиент.
plt.quiver(
    point_for_vectors[0], point_for_vectors[1],
    g_unit[0], g_unit[1],
    angles="xy", scale_units="xy", scale=1,
    color="red", width=0.007, label="grad f"
)
plt.quiver(
    point_for_vectors[0], point_for_vectors[1],
    -g_unit[0], -g_unit[1],
    angles="xy", scale_units="xy", scale=1,
    color="blue", width=0.007, label="-grad f"
)

plt.title("Градиент и антиградиент на линиях уровня")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
save_current_figure("04_gradient_antigradient.png")


# ------------------------------------------------------------
# 6. Метод градиентного спуска для функции двух переменных
# ------------------------------------------------------------
def gradient_descent_2d(start_point, eps=1e-3, max_iter=5000, alpha0=0.5):
    """
    Градиентный спуск с автоматическим уменьшением шага.

    Остановка выполняется, если:
    1) норма градиента меньше eps;
    2) длина очередного шага меньше eps.
    """
    point = np.array(start_point, dtype=float)
    path = [point.copy()]
    values = [f_value(point[0], point[1])]

    for iteration in range(max_iter):
        grad = gradient(point[0], point[1])
        grad_norm = np.linalg.norm(grad)

        if grad_norm < eps:
            break

        current_value = f_value(point[0], point[1])
        alpha = alpha0

        # Backtracking line search: уменьшаем шаг, пока функция не начнет убывать.
        while alpha > 1e-12:
            new_point = point - alpha * grad
            new_value = f_value(new_point[0], new_point[1])

            if np.isfinite(new_value) and new_value <= current_value - 1e-4 * alpha * grad_norm ** 2:
                break

            alpha *= 0.5

        step_length = np.linalg.norm(new_point - point)
        point = new_point
        path.append(point.copy())
        values.append(new_value)

        if step_length < eps:
            break

    return point, f_value(point[0], point[1]), np.array(path), np.array(values)


start_point = np.array([-5.0, -0.5])
epsilon = 1e-3
minimum_point, minimum_value, gd_path, gd_values = gradient_descent_2d(start_point, eps=epsilon)

print("\n2) Метод градиентного спуска для функции двух переменных")
print(f"Начальная точка: x0 = {start_point[0]:.6f}, y0 = {start_point[1]:.6f}")
print(f"Точность epsilon = {epsilon}")
print(f"Количество итераций: {len(gd_path) - 1}")
print(f"Найденная точка минимума: x = {minimum_point[0]:.6f}, y = {minimum_point[1]:.6f}")
print(f"Значение функции в найденной точке: f_min = {minimum_value:.6f}")
print(f"Норма градиента в найденной точке: {np.linalg.norm(gradient(minimum_point[0], minimum_point[1])):.6e}")

plt.figure(figsize=(9, 7))
contours = plt.contour(X, Y, Z, levels=25)
plt.clabel(contours, inline=True, fontsize=8)
plt.plot(gd_path[:, 0], gd_path[:, 1], marker="o", markersize=3, label="траектория градиентного спуска")
plt.scatter(start_point[0], start_point[1], s=110, marker="s", label="начальная точка")
plt.scatter(minimum_point[0], minimum_point[1], s=130, marker="*", label="найденный минимум")
plt.title("Градиентный спуск на контурном графике")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
save_current_figure("05_gradient_descent_contour.png")

plt.figure(figsize=(9, 5))
plt.plot(np.arange(len(gd_values)), gd_values, marker="o", markersize=3)
plt.title("Убывание значения функции при градиентном спуске")
plt.xlabel("Номер итерации")
plt.ylabel("f(x, y)")
plt.grid(True)
save_current_figure("06_function_value_by_iteration.png")


# ============================================================
# ЧАСТЬ 2. ЛИНЕЙНАЯ РЕГРЕССИЯ
# Вариант 9:
# x_i = 0.05 * i, i = 1..20
# y_i = e^(-x_i) + 0.2 * rnd
# ============================================================
print("\n" + "=" * 70)
print("ЧАСТЬ 2")
print("Генерация данных и линейная регрессия")
print("Формулы варианта 9:")
print("x_i = 0.05 * i, i = 1..20")
print("y_i = e^(-x_i) + 0.2 * rnd")

# ------------------------------------------------------------
# 1. Генерация случайных точек
# ------------------------------------------------------------
i_values = np.arange(1, 21)
x_data = 0.05 * i_values
noise = rng.normal(loc=0.0, scale=1.0, size=len(x_data))
y_data = np.exp(-x_data) + 0.2 * noise

print("\nСгенерированные точки:")
for i, x_i, y_i in zip(i_values, x_data, y_data):
    print(f"i={i:2d}: x={x_i:.4f}, y={y_i:.4f}")

plt.figure(figsize=(8, 6))
plt.scatter(x_data, y_data, label="сгенерированные точки")
plt.title("Диаграмма рассеяния")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
save_current_figure("07_scatter_plot.png")


# ------------------------------------------------------------
# 2. Линейная регрессия вручную методом наименьших квадратов
#    y_hat = w*x + b
# ------------------------------------------------------------
X_design = np.column_stack((x_data, np.ones_like(x_data)))
w_manual, b_manual = np.linalg.lstsq(X_design, y_data, rcond=None)[0]
y_pred_manual = w_manual * x_data + b_manual
mse_manual = mean_squared_error(y_data, y_pred_manual)
r2_manual = r2_score(y_data, y_pred_manual)

print("\n1) Линейная регрессия вручную методом наименьших квадратов")
print(f"w = {w_manual:.6f}")
print(f"b = {b_manual:.6f}")
print(f"MSE = {mse_manual:.6f}")
print(f"R^2 = {r2_manual:.6f}")

x_line = np.linspace(x_data.min(), x_data.max(), 200)
y_line_manual = w_manual * x_line + b_manual

plt.figure(figsize=(8, 6))
plt.scatter(x_data, y_data, label="сгенерированные точки")
plt.plot(x_line, y_line_manual, label="линейная аппроксимация МНК")
plt.title("Линейная аппроксимация методом наименьших квадратов")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
save_current_figure("08_manual_linear_regression.png")


# ------------------------------------------------------------
# 3. Линейная регрессия через sklearn LinearRegression
# ------------------------------------------------------------
model = LinearRegression()
model.fit(x_data.reshape(-1, 1), y_data)

w_sklearn = model.coef_[0]
b_sklearn = model.intercept_
y_pred_sklearn = model.predict(x_data.reshape(-1, 1))
mse_sklearn = mean_squared_error(y_data, y_pred_sklearn)
r2_sklearn = model.score(x_data.reshape(-1, 1), y_data)

print("\n2) Линейная регрессия через sklearn.LinearRegression")
print(f"w = {w_sklearn:.6f}")
print(f"b = {b_sklearn:.6f}")
print(f"MSE = {mse_sklearn:.6f}")
print(f"R^2 = {r2_sklearn:.6f}")


# ------------------------------------------------------------
# 4. Линейная регрессия методом градиентного спуска
# ------------------------------------------------------------
def linear_regression_gradient_descent(x, y, learning_rate=0.3, eps=1e-8, max_iter=5000):
    """Градиентный спуск для y_hat = w*x + b."""
    n = len(x)
    w = 0.0
    b = 0.0

    history = []
    errors = []

    for iteration in range(max_iter):
        y_pred = w * x + b
        error = np.mean((y_pred - y) ** 2)

        history.append((w, b))
        errors.append(error)

        dw = (2 / n) * np.sum((y_pred - y) * x)
        db = (2 / n) * np.sum(y_pred - y)

        new_w = w - learning_rate * dw
        new_b = b - learning_rate * db

        step = np.sqrt((new_w - w) ** 2 + (new_b - b) ** 2)
        w, b = new_w, new_b

        if step < eps:
            break

    return w, b, np.array(history), np.array(errors)


w_gd, b_gd, regression_path, regression_errors = linear_regression_gradient_descent(
    x_data,
    y_data,
    learning_rate=0.3,
    eps=1e-8,
    max_iter=5000
)

y_pred_gd = w_gd * x_data + b_gd
mse_gd = mean_squared_error(y_data, y_pred_gd)
r2_gd = r2_score(y_data, y_pred_gd)

print("\n3) Линейная регрессия методом градиентного спуска")
print(f"Количество итераций: {len(regression_errors)}")
print(f"w = {w_gd:.6f}")
print(f"b = {b_gd:.6f}")
print(f"MSE = {mse_gd:.6f}")
print(f"R^2 = {r2_gd:.6f}")

# График шагов градиентного спуска: как менялась прямая на разных итерациях.
plt.figure(figsize=(9, 6))
plt.scatter(x_data, y_data, label="сгенерированные точки")

selected_iterations = [0, 1, 5, 20, 100, len(regression_path) - 1]
selected_iterations = sorted(set(idx for idx in selected_iterations if 0 <= idx < len(regression_path)))

for idx in selected_iterations:
    w_i, b_i = regression_path[idx]
    plt.plot(x_line, w_i * x_line + b_i, label=f"итерация {idx}")

plt.title("Визуализация шагов градиентного спуска для линейной регрессии")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
save_current_figure("09_regression_gradient_descent_steps.png")

# График зависимости ошибки от номера итерации.
plt.figure(figsize=(9, 5))
plt.plot(np.arange(len(regression_errors)), regression_errors)
plt.title("Зависимость ошибки MSE от номера итерации")
plt.xlabel("Номер итерации")
plt.ylabel("MSE")
plt.grid(True)
save_current_figure("10_regression_error_by_iteration.png")

# Итоговый график: точки + все три варианта регрессии.
plt.figure(figsize=(9, 6))
plt.scatter(x_data, y_data, label="сгенерированные точки")
plt.plot(x_line, w_manual * x_line + b_manual, label="МНК вручную")
plt.plot(x_line, w_sklearn * x_line + b_sklearn, "--", label="sklearn LinearRegression")
plt.plot(x_line, w_gd * x_line + b_gd, ":", label="градиентный спуск")
plt.title("Сравнение трех способов линейной регрессии")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
save_current_figure("11_regression_comparison.png")


print("\n" + "=" * 70)
print("ГОТОВО")
print("Все графики построены.")
if SAVE_PLOTS:
    print(f"Картинки сохранены в папку: {RESULTS_DIR}")
if SHOW_PLOTS:
    print("Закройте окна с графиками, чтобы программа завершилась.")
else:
    print("Окна графиков не открывались: все картинки сохранены в папку results_variant9.")
print("=" * 70)

if SHOW_PLOTS:
    plt.show()
