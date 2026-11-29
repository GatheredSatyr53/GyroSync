# GyroSync

Программное приложение к НИР 2026 по динамическим зонам синхронизации в бигармонической фазовой модели кольцевого лазера. В репозитории собраны вычислительные методы, сценарии численных экспериментов и сохранённые материалы отчёта v4.

## Математическая постановка

$$
\dot\varphi=\Omega+\Omega_B s(t)-b\sin\varphi-c\sin(2\varphi).
$$

Здесь $\Omega$ — невзаимность от угловой скорости, $\Omega_B$ — амплитуда частотной подставки, $b$ и $c$ — коэффициенты первой и второй гармоник связи. Меандр $s(t)$ равен $+1$ на первой половине периода $T_B$ и $-1$ на второй. Код переводит входные частоты из Гц в рад/с множителем $2\pi$ в сценариях экспериментов. Период задаётся в секундах.

Поднятие карты Пуанкаре $F$ получается композицией двух автономных потоков за $T_B/2$ с параметрами $a_\pm=\Omega\pm\Omega_B$. Число вращения равно $\lim_{k\to\infty}(F^k(x)-x)/(2\pi k)$. Зоне $p/q$ соответствует уравнение $G(x)=F^q(x)-x-2\pi p=0$. Границы зоны ищутся по экстремумам $G$, а устойчивость орбиты оценивается по мультипликатору $(F^q)'(x)$. Сеточная карта показывает обнаруженные орбиты. Для узких зон используется отдельное уточнение границ.

При малой второй гармонике коэффициент линейного раскрытия зоны равен размаху функции компенсации $h=-G_c/G_\Omega$, вычисленной в невозмущённом резонансе. Исчезновение этого размаха подавляет линейный вклад в ширину зоны.

### Происхождение параметров

| Параметр | Значение в базовом расчёте | Происхождение |
| --- | ---: | --- |
| Период подставки $T_B$ | 4 мс | Значение из реальной системы |
| Коэффициент первой гармоники $b/(2\pi)$ | 300 Гц | Базовое значение из реальной системы. Остальные значения в развёртках модельные |
| Амплитуда подставки $\Omega_B/(2\pi)$ | 6000 Гц | Модельный выбор |
| Коэффициент второй гармоники $c/(2\pi)$ | 100 Гц | Модельный выбор, варьируется между сериями |
| Невзаимность $\Omega/(2\pi)$ | Зависит от серии | Модельная развёртка |

Значения периода в дополнительных расчётах масштабирования и значения коэффициента первой гармоники вне базового случая заданы в рамках модели. Ширины зон, критические частоты, мультипликаторы и карты получены численно для этой модели. Аппаратные измерения в набор данных не входят.

## Методы и структура

- `models/` задаёт модели Адлера и бигармонического фазового уравнения.
- `operators/mobius.py` реализует точный матричный поток при $c=0$ после подстановки $u=\tan(\varphi/2)$. Число вращения учитывает полные обороты поднятия.
- `operators/integral_flow.py` реализует интегральный поток. Сценарий `compare_biharmonic` сверяет его с численным интегрированием DOP853.
- `operators/fourier_flow.py` строит спектральное представление автономного потока в режиме дрейфа с фиксированным или адаптивным порядком. Коэффициенты вычисляются квадратурой, прямыми свёртками ряда Лорана или методом Лорана — Мёбиуса. В последнем используются линейные рекурсии, оценка хвоста и повышение точности арифметики при необходимости.
- `analysis/` содержит вычисление числа вращения, поиск захвата и границ зон.
- `experiments/` содержит запускаемые модули.
- `results/report-v4/` содержит исходные CSV и рисунки, включённые в отчёт. Результаты повторных запусков пишутся отдельно.

## Установка

Проверенная среда — CPython 3.15.2. Используйте команды из корня репозитория.

```sh
python -m venv .venv
```

Активируйте окружение командой `.\.venv\Scripts\Activate.ps1` в PowerShell или `source .venv/bin/activate` в Bash, затем установите зависимости.

```sh
python -m pip install -r requirements.txt
python -m pip check
```

## Воспроизведение экспериментов

Быстрая проверка одногармонического случая и полный сценарий устойчивости из отчёта.

```sh
python -m experiments.compare_adler
python -m experiments.compare_biharmonic --periods 5
python -m experiments.laurent_stability
```

Спектральные эксперименты, сравнение потоков и обзорная карта. Пороговый эксперимент, построение лестницы и карты могут занять несколько минут или дольше. Времена выполнения зависят от компьютера. Для исходной таблицы фиксированных порядков в отчёте аппаратная платформа и протокол замеров не указаны. Для короткого порогового запуска добавьте `--gaps 0.01`.

```sh
mkdir results/generated
python -m experiments.compare_fourier --adaptive --phase-points 256 --edge-tol 1e-9
python -m experiments.compare_fourier --adaptive --coefficient-method laurent
python -m experiments.compare_fourier --adaptive --coefficient-method laurent-mobius
python -m experiments.fourier_spectrum --output results/generated/fourier_spectrum.png
python -m experiments.fourier_decay --output results/generated/fourier_decay.png
python -m experiments.laurent_precision
python -m experiments.laurent_threshold
python -m experiments.laurent_staircase --output results/generated/laurent_staircase.png
python -m experiments.synchronization_map --flow fourier --order 8 --output results/generated/synchronization_map_fourier.png
```

Раскрытие и подавление дробных зон. Первый сценарий создаёт каталог `subharmonic_opening/`. Сценарий карты читает CSV критической амплитуды. Проверка периодов читает CSV карты и её минимумов.

```sh
python -m experiments.subharmonic_opening
python -m experiments.first_harmonic_scaling
python -m experiments.quarter_lock_dip
python -m experiments.quarter_lock_critical_drive
python -m experiments.quarter_lock_map
python -m experiments.quarter_lock_periods
python -m experiments.quarter_lock_half_periods
```

| Эксперимент | Сохранённые CSV в `results/report-v4/data/` |
| --- | --- |
| Раскрытие пяти дробных зон | `widths.csv`, `fits.csv` |
| Степенной закон по первой гармонике | `first_harmonic_scaling.csv`, `first_harmonic_fits.csv` |
| Провал зоны 1/4 | `quarter_lock_dip.csv`, `quarter_lock_dip_widths.csv` |
| Критическая первая гармоника | `quarter_lock_critical_drive.csv` |
| Карта подавления и проверка периодов | `quarter_lock_map.csv`, `quarter_lock_map_minima.csv`, `quarter_lock_period_checks.csv` |
| Вклады полупериодов | `quarter_lock_half_periods.csv` |

Папка `results/report-v4/figures/` хранит графики в оформлении отчёта. Сценарии компенсации и степенного закона сохраняют соответствующие вычислительные графики под именами `half_lock_compensation.png`, `subharmonic_compensation.png` и `first_harmonic_scaling.png`. В отчёте им соответствуют `comp_12.png`, `comp_other.png` и `opening_coeffs.png`. Численные сравнения выполняйте с допусками, особенно вблизи порога дрейфа и в минимумах ширины. Побайтовая идентичность повторных расчётов и оформления рисунков не требуется.

