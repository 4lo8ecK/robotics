#region header

import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from typing import Callable, Any, TypeAlias
from numpy.typing import NDArray, ArrayLike
from collections.abc import Sequence

array_t: TypeAlias = NDArray[np.number]

# промежуток для рандомных чисел векторов сдвига
SHIFT_MAX: int = 5
SHIFT_MIN: int = -SHIFT_MAX
SEED = None

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(seed=SEED)

# константа как в UE5
SMALL_NUMBER = 1e-8

# ue_is_nearly_zero(val: float) -> bool -- копирка bool IsNearlyZero(float, float) из UE5
def is_zero(val: float, small_number: float = SMALL_NUMBER) -> bool: return abs(val) < (small_number * 10)
def is_eq(a: float, b: float, small_number: float = SMALL_NUMBER) -> bool: return abs(a - b) < (small_number * 10)
def is_pi(val: float, small_number: float = SMALL_NUMBER) -> bool: return abs(val - np.pi) < (small_number * 10)

def style(*args: int) -> str:
    res = "\x1b[0"
    for i in args: res += ";" + str(i)
    return res + "m"

REDB = style(1, 31)
GRNB = style(1, 32)
YLWB = style(1, 33)

RED	= style(31)
GRN	= style(32)
YLW	= style(33)
BLD	= style(1)
CLS	= style(0)

def check(expr) -> str: return f"{GRNB}OK{CLS}" if expr else f"{REDB}FAIL{CLS}"

# для преобразования из декартовой системы координат в полярную 
def dec2rad(x: float, y: float, rad: bool = True) -> tuple[float, float]:
	if rad: return float(np.sqrt(x**2 + y**2)), float(np.atan2(y, x))
	return float(np.sqrt(x**2 + y**2)), float(np.rad2deg(np.atan2(y, x)))

# для преобразования из полярной системы координат в декартову 
def rad2dec(r: float, phi: float) -> tuple[float , float]:
	return float(r*np.cos(phi)), float(r*np.sin(phi))

L1, L2 = 0.5, 0.35

#endregion

#region task 1

# прямая кинематка 
# по сути это сумма направляющих векторов костей
def fk2(q: array_t) -> array_t:
	return np.array([
		L1 * np.cos(q[0]) + L2 * np.cos(q[0] + q[1]),
		L1 * np.sin(q[0]) + L2 * np.sin(q[0] + q[1])
	])

# якобиан - то же, что и матрица преобразования
# матрица частных производных функций 
# |dx/du dx/dv|
# |dy/du dy/dv|
# аналитический метод
def jac2(q: array_t) -> array_t:
	sin1, cos1 = np.sin(q[0]), np.cos(q[0])
	sin12, cos12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
	# x в fk2 = L1 * cos(q0) + L2 * cos(q0 + q1) 
	# y в fk2 = L1 * sin(q0) + L2 * sin(q0 + q1) 
	# dx/dq0 = - L1*sin(q0) - L2 * sin(q0 + q1)
	# dx/dq1 = - L2 * sin(q0 + q1)
	# то же и для y
	return np.array([
		[-L1*sin1-L2*sin12, -L2*sin12],
		[L1*cos1+L2*cos12, L2*cos12]
	])

# формула нахождения якобиана методом центральной разности
# df/dx_i = (f(x + h*e_i) - f(x - h*e_i)) / 2h

# производная f"(x) при конкретных e_i и h

# метод центральной разности
def dif_center(f: Callable, x: Any, e: array_t, h: float = SMALL_NUMBER) -> Any:
	return (f(x + h*e) - f(x - h*e)) / (2*h)

# метод односторонней разности
def dif_right(f: Callable, x: Any, e: array_t, h: float = SMALL_NUMBER) -> Any:
	return (f(x + h*e) - f(x)) / h

# якобиан получается численным методом
def jac2_num(f: Callable, q: array_t, h: float = SMALL_NUMBER, dif: Callable = dif_center):
	return np.column_stack([dif(fk2, q, e, h) for e in np.eye(2)])
	
def task_1(): 
	q = rng.uniform(SHIFT_MIN, SHIFT_MAX, 2)
	h = 1e-6

	jac_a = jac2(q)
	jac_n1 = jac2_num(fk2, q, h=h, dif=dif_center)
	jac_n2 = jac2_num(fk2, q, h=h, dif=dif_right)

	err_1 = np.abs(jac_a - jac_n1).max()	# разница м/у аналитическим и численным методом при использовании dif_center
	err_2 = np.abs(jac_a - jac_n2).max()	# аналитический и численный метод при использованиии dif_right
	err_3 = np.abs(jac_n1 - jac_n2).max()	# разница м/у разными методами нахождения производной

	con1 = is_zero(err_1, 1e-11)
	con2 = is_zero(err_2, 1e-11)
	
	print(f"{YLW}Проверка расхождения аналитического и численного методов нахождения якобиана{CLS}")
	print(f"{BLD}При q = {q}, h = {h:.0e}{CLS}")
	print(f"Макс. расхождение (при dif_center):\t{err_1:.4e}\t=> {check(con1)}")
	print(f"Макс. расхождение (при dif_right):\t{err_2:.4e}\t=> {check(con2)}")
	print(f"Макс. расхождение м/у якобианами:\t{err_3:.4e}")

	jac_det = np.linalg.det(jac_a)
	chk = L1 * L2 * np.sin(q[1])
	delta = abs(jac_det - chk)
	con = is_zero(delta, 1e-11)
	
	print(f"{YLW}Проверка определителя{CLS}")
	print(f"det(J)\t\t= {jac_det:.4e}")
	print(f"l1*l2*sin(q2)\t= {chk:.4e}")
	print(f"delta\t\t= {delta:.4e}\t=> {check(con)}")

#endregion

#region task 2

# инверсная кинематика
# по формулам из теоретической справки
def ik2_analytic(target: array_t):
	x, y = target
	r2 = x*x + y*y
	cos_q2 = (r2 - L1**2 - L2**2) / (2 * L1 * L2)

	# значения вне зоны
	if abs(cos_q2 > 1): return []

	res = []
	for sign in (-1, 1):
		q2 = sign * np.arccos(cos_q2)
		q1 = np.atan2(y, x) - np.atan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
		res += [np.array([q1, q2])]
	return res

def task_2():
	p1 = np.array([0.55, 0.3])
	p2 = np.array([0.95, 0])

	r_in, r_out = abs(L1 - L2), L1 + L2

	print(f"{YLW}Рабочая зона{CLS}")
	print(f"{BLD}От {r_in:.2f} до {r_out:.2f}{CLS}")

	print(f"{YLW}Проверка количества решений и невязки{CLS}")
	p1_sol = ik2_analytic(p1)

	print(f"Точка {p1} внутри рабочей зоны")
	print(f"{BLD}n\tq \t\t\tневязка{CLS}")
	for i, q in enumerate(p1_sol):
		norm = np.linalg.norm(fk2(q) - p1)
		print(f"{i}\t{q}\t{norm:.2e}\t=> {check(is_zero(norm))}")
	
	print(f"\nТочка {p2} вне рабочей зоны")
	print(f"Количество решений - {len(ik2_analytic(p2))}")

#endregion

#region task 3

def ik2_newton(target: array_t, q: array_t | ArrayLike, damp: Any = 0, treshold: float = SMALL_NUMBER, iter_count: int = 50):
	q = np.asarray(q).copy()
	hist: list = []
	for i in range(iter_count):
		tmp_res = fk2(q) - target
		tmp_res_norm = np.linalg.norm(tmp_res)
		hist += [tmp_res_norm]
		if is_zero(tmp_res_norm, treshold):
			return q, hist
		J = jac2(q)
		if damp > 0:
			dq = np.linalg.solve(J.T @ J + damp**2 * np.eye(2), -J.T @ tmp_res)
		else:
			try: 
				dq = np.linalg.solve(J, -tmp_res)
			except np.linalg.LinAlgError:
				return q, hist
		q += dq
	hist += [np.linalg.norm(fk2(q) - target)]
	return q, hist

def task_3():
	r_in, r_out = abs(L1 - L2), L1 + L2
	target = rng.uniform(-1, 1, 2)
	q0 = np.array([0, 1.2])
	q_solved, hist = ik2_newton(target, q0, treshold=1e-11, iter_count=50)

	rad_target = dec2rad(target[0], target[1], False)

	is_target_inside = f"{GRNB}ВНУТРИ{CLS}" if r_in <= rad_target[0] <= r_out else f"{REDB}СНАРУЖИ{CLS}"

	print("История невязок")
	for i in hist: print(f"{i:.0e}", end=" ")
	print()
	ratios = [(hist[k+1] / hist[k]**2) for k in range(len(hist)-1)]
	for i in ratios: print(f"{i:.2f}", end=" ")
	print('\n')

	print(f"Рабочая зона - от {BLD}{r_in:.2f} до {r_out:.2f}{CLS}")
	print(f"target = {target}\nq0 = {q0}\nq = {q_solved}\n")
	print(f"{BLD}Точка {is_target_inside} рабочей зоны, r = {BLD}{rad_target[0]:.4f}{CLS}, phi = {BLD}{rad_target[1]:.4f}{CLS}")
	print(f"Кол-во итераций:\t{len(hist) - 1}\nНевязка (первая):\t{hist[0]:.2e}\nНевязка (последняя):\t{hist[-1]:.2e}")
	print(f"\n{BLD}Проверка итоговой невязки => {check(is_zero(hist[-1]))}{CLS}")

#endregion

#region task 4

def task_4():
	n = 220
	target = np.array([0.55, 0.30])
	g = np.linspace(-np.pi, np.pi, n)
	Q1, Q2 = np.meshgrid(g, g)
	basin = np.zeros((n, n))
	iters_map = np.zeros((n, n))

	for i in range(n):
		for j in range(n):
			q, h = ik2_newton(target, [Q1[i, j], Q2[i, j]], iter_count=40)
			iters_map[i, j] = len(h) - 1
			if h[-1] > 1e-8:
				basin[i, j] = 0
			else:
				basin[i, j] = 1 if np.sin(q[1]) > 0 else 2
	frac = [np.mean(basin == k) for k in (0, 1, 2)]

	print("Cетка %dx%d начальных приближений" % (n, n))
	print("не сошлось %.1f %%, локоть вверх %.1f %%, локоть вниз %.1f %%" % tuple(100 * f for f in frac))
	print("среднее число итераций %.1f, максимум %d" % (iters_map.mean(), int(iters_map.max())))
	assert frac[1] > 0.3 and frac[2] > 0.3

	fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
	axs[0].imshow(basin, extent=[-np.pi, np.pi, -np.pi, np.pi], origin="lower", cmap="coolwarm", interpolation="nearest")
	axs[0].set_title("бассейны притяжения"); axs[0].set_xlabel("q1"); axs[0].set_ylabel("q2")
	im = axs[1].imshow(np.minimum(iters_map, 20), extent=[-np.pi, np.pi, -np.pi, np.pi], origin="lower", cmap="viridis", interpolation="nearest")
	axs[1].set_title("число итераций")
	axs[1].set_xlabel("q1")
	plt.colorbar(im, ax=axs[1])
	plt.tight_layout()
	plt.show()

#endregion

#region task 5

def task_5():
	deltas = np.logspace(-1, -6, 6)
	its = []
	conds = []

	for d in deltas:
		tg = np.array([L1 + L2 - d, 0.0])
		sol = ik2_analytic(tg)[0]
		conds.append(np.linalg.cond(jac2(sol)))
		q, hist = ik2_newton(tg, sol + np.array([0.1, 0.2]))
		its.append(len(hist) - 1)

	print("delta    cond J   iters")
	for d, c, n in zip(deltas, conds, its):
		print(f"{d:.0e} {c:9.1f} {n:5d}")

	slope = np.polyfit(np.log(deltas), np.log(conds), 1)[0]
	print(f"наклон: {slope:.4f}")

#endregion

#region task 6

def task_6():
	target = rng.uniform(-1, 1, 2)

	res = least_squares(lambda q: fk2(q) - target, x0=[0.0, 1.2],		# type: ignore
	                    jac=lambda q: jac2(q),		# type: ignore
						bounds=([-np.pi, 0.05], [np.pi, np.pi]))
	
	print(f"решение: {res.x} невязка:\t{np.linalg.norm(res.fun):.4f}\t\t\tвызовов: {res.nfev}")

	tu = np.array([1.2, 0.0])
	res2 = least_squares(lambda q: fk2(q) - tu,		# type: ignore
	                     x0=[0.3, 0.5], 
	                     jac=lambda q: jac2(q),		# type: ignore
						 bounds=([-np.pi, 0.05], [np.pi, np.pi]))
	print(f"q =\t {res2.x} кончик:\t{fk2(res2.x)}\tневязка: {np.linalg.norm(res2.fun):.4f}")

#endregion 

def task_7(): pass


#region main
# int main(int argc, char** argv) ;P
LAB_TASKS = [task_1, task_2, task_3, task_4, task_5, task_6, task_7]
if __name__ == "__main__":
	try:	
		# если нет аргументов, выполняются все задания
		if len(sys.argv) == 1:
			for i in range(len(LAB_TASKS)):
				print(f"{YLWB}Задание {i + 1}{CLS}")
				LAB_TASKS[i]()
				print("\n")
		# выполняется задание, указанное в аргументе
		if len(sys.argv) == 2:
			id = int(sys.argv[1])
			print(f"{YLWB}Задание {id}{CLS}")
			LAB_TASKS[id - 1]()

	except KeyboardInterrupt:
		sys.exit(0)
#endregion