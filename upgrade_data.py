import pandas as pd
import numpy as np

# 1. Загружаем твой реальный файл
try:
    df = pd.read_csv('data.csv')
    print(f"Загружено {len(df)} строк из твоего data.csv")
except FileNotFoundError:
    print("ОШИБКА: Файл data.csv не найден! Положи его в ту же папку.")
    exit()

n = len(df)

# 2. Добавляем 4 новых категорийных признака (Требование Этапа 0)
# Если у тебя уже есть колонка 'ts' (timestamp), конвертируем её в дату
if 'ts' in df.columns:
    df['Дата'] = pd.to_datetime('2023-06-01') + pd.to_timedelta(df['ts'], unit='s')
else:
    # Если колонки ts нет, просто генерируем даты с интервалом 10 минут
    df['Дата'] = pd.date_range(start='2023-06-01', periods=n, freq='10min')

df['Зона'] = np.random.choice(['Центр', 'Север', 'Юг', 'Запад', 'Запретная'], n)
df['Тип_БПЛА'] = np.random.choice(['Квадрокоптер', 'Гексакоптер', 'Самолетный'], n)
df['Режим_полета'] = np.random.choice(['Патрулирование', 'Доставка', 'Съемка', 'Ожидание'], n)

# 3. ВНЕДРЕНИЕ СИЛЬНЫХ ВЫБРОСОВ (для демонстрации работы нормализации)
# Внедряем аварии и сбои датчиков в первые строки датасета
if 'alt' in df.columns:
    df.loc[df.index[0], 'alt'] = 15000   # Сбой альтиметра (аномальная высота)
    df.loc[df.index[1], 'alt'] = 12000
    df.loc[df.index[2], 'alt'] = -500    # Ошибка (отрицательная высота)
if 'batt' in df.columns:
    df.loc[df.index[3], 'batt'] = 150    # Ошибка калибровки батареи (>100%)
    df.loc[df.index[4], 'batt'] = -10    # Ошибка (отрицательный заряд)
if 'gps' in df.columns:
    df.loc[df.index[5], 'gps'] = -5.0    # Ошибка (отрицательная точность GPS)
if 'imgs' in df.columns:
    df.loc[df.index[6], 'imgs'] = 5000   # Сбой счётчика снимков

# 4. Сохраняем расширенный датасет
df.to_csv('drone_data_extended.csv', index=False, encoding='utf-8-sig')
print(f"Файл drone_data_extended.csv успешно создан! (Добавлено 4 признака и внедрены выбросы)")