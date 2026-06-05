import tkinter as tk
from tkinter import filedialog, messagebox
import ttkbootstrap as tb
from ttkbootstrap.constants import *
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# ── Этап 1. Инициализация и загрузка данных ──
df_raw = pd.read_csv('drone_data_extended.csv', encoding='utf-8-sig')
df_raw['Дата'] = pd.to_datetime(df_raw['Дата'])
df_work = df_raw.copy()

fig = plt.Figure(figsize=(10, 6), dpi=100, facecolor='#F5F5F5')
canvas = None
current_chart = "line"

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False


# ── Этап 2. Предобработка и Feature Engineering ──
def preprocess_data(filter_zone="Все", filter_drone="Все", use_normalization=True):
    global df_work
    df_work = df_raw.copy()

    for col in ['Зона', 'Тип_БПЛА', 'Режим_полета']:
        df_work[col] = df_work[col].astype('category')

    if filter_zone != "Все":
        df_work = df_work[df_work['Зона'] == filter_zone].copy()
    if filter_drone != "Все":
        df_work = df_work[df_work['Тип_БПЛА'] == filter_drone].copy()

    if use_normalization:
        if not df_work.empty:
            def remove_group_outliers(group):
                q1 = group.quantile(0.25)
                q3 = group.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                if lower < 0: lower = 0
                upper = q3 + 1.5 * iqr
                return group.clip(lower, upper)

            df_work['alt'] = df_work.groupby('Зона', observed=True)['alt'].transform(remove_group_outliers)

        df_work['alt'] = df_work['alt'].clip(lower=0)
        df_work['batt'] = df_work['batt'].clip(0, 100)
        df_work['gps'] = df_work['gps'].clip(lower=0)

    df_work['alt'] = df_work['alt'].fillna(0)
    df_work['batt'] = df_work['batt'].fillna(0)
    df_work['imgs'] = df_work['imgs'].fillna(0)
    df_work['imgs_per_batt'] = df_work['imgs'] / (df_work['batt'] + 1e-8)

    return df_work


# ── Этап 4. Функции отрисовки графиков ──
def clear_figure():
    fig.clear()


def update_plot():
    clear_figure()
    ax = fig.add_subplot(111)
    ax.set_facecolor('#FFFFFF')

    text_color = '#2c3e50'
    use_norm = norm_var.get()
    zone = combo_zone.get()
    drone = combo_drone.get()

    df_plot = preprocess_data(zone, drone, use_norm)

    if df_plot.empty:
        ax.text(0.5, 0.5, "Нет данных для отображения", ha='center', va='center', fontsize=14, color=text_color)
        canvas.draw()
        return

    if current_chart == "line":
        resampled = df_plot.set_index('Дата').resample('h')['alt'].mean().reset_index()
        sns.lineplot(data=resampled, x='Дата', y='alt', ax=ax, color='#2980b9', marker='o', markersize=4)
        ax.set_title("Динамика средней высоты полёта по часам" + (" БЕЗ НОРМАЛИЗАЦИИ" if not use_norm else ""),
                     color=text_color, fontsize=12)
        ax.set_xlabel("Время", color=text_color)
        ax.set_ylabel("Высота (м)", color=text_color)
        ax.tick_params(axis='x', rotation=45, colors=text_color)
        ax.tick_params(axis='y', colors=text_color)

    elif current_chart == "bar":
        sns.barplot(data=df_plot, x='Зона', y='batt', ax=ax, palette='magma', errorbar=None)
        ax.set_title("Средний заряд батареи по зонам" + (" БЕЗ НОРМАЛИЗАЦИИ" if not use_norm else ""),
                     color=text_color, fontsize=12)
        ax.set_ylabel("Заряд батареи (%)", color=text_color)
        ax.set_xlabel("Зона полёта", color=text_color)
        ax.tick_params(axis='x', colors=text_color)
        ax.tick_params(axis='y', colors=text_color)

    elif current_chart == "scatter":
        sns.scatterplot(data=df_plot, x='alt', y='gps', hue='Тип_БПЛА', ax=ax, s=60, palette='Set2')
        ax.set_title("Высота vs Точность GPS" + (" БЕЗ НОРМАЛИЗАЦИИ" if not use_norm else ""), color=text_color,
                     fontsize=12)
        ax.set_xlabel("Высота (м)", color=text_color)
        ax.set_ylabel("Точность GPS (м)", color=text_color)
        ax.tick_params(axis='x', colors=text_color)
        ax.tick_params(axis='y', colors=text_color)
        ax.legend(facecolor='#FFFFFF', edgecolor='#cccccc', labelcolor=text_color)

    elif current_chart == "heatmap":
        cols = ['alt', 'batt', 'imgs', 'gps', 'imgs_per_batt']
        corr = df_plot[cols].corr()
        sns.heatmap(corr, annot=True, cmap='YlGnBu', ax=ax, center=0, fmt=".2f", linewidths=1, linecolor='white')
        ax.set_title("Матрица корреляции телеметрии" + (" БЕЗ НОРМАЛИЗАЦИИ" if not use_norm else ""),
                     color=text_color, fontsize=12)
        ax.tick_params(axis='x', colors=text_color)
        ax.tick_params(axis='y', colors=text_color)

    fig.tight_layout()
    canvas.draw_idle()


def set_chart(chart_type):
    global current_chart
    current_chart = chart_type
    update_plot()


def export_plot():
    filepath = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
    if filepath:
        fig.savefig(filepath, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
        messagebox.showinfo("Экспорт", f"График успешно сохранен в {filepath}!")


# ── Этап 3 и 5. Встраивание Figure и GUI ──
root = tb.Window(title="Дашборд: Аналитика телеметрии БПЛА", themename="cosmo", size=(1300, 850))
root.configure(bg="#F5F5F5")

# 1. СНАЧАЛА ФИКСИРУЕМ ВЕРХНЮЮ ПАНЕЛЬ
top_frame = tb.Frame(root)
top_frame.pack(side=tk.TOP, fill=tk.X, padx=15, pady=(15, 5))

tb.Label(top_frame, text="Зона полёта:").pack(side=tk.LEFT, padx=(0, 5))
combo_zone = tb.Combobox(top_frame, values=["Все"] + list(df_raw['Зона'].unique()), state="readonly", width=14,
                         bootstyle="secondary")
combo_zone.set("Все")
combo_zone.pack(side=tk.LEFT, padx=5)

tb.Label(top_frame, text="Тип БПЛА:").pack(side=tk.LEFT, padx=(15, 5))
combo_drone = tb.Combobox(top_frame, values=["Все"] + list(df_raw['Тип_БПЛА'].unique()), state="readonly", width=16,
                          bootstyle="secondary")
combo_drone.set("Все")
combo_drone.pack(side=tk.LEFT, padx=5)

norm_var = tk.BooleanVar(value=True)
chk_norm = tb.Checkbutton(top_frame, text="Нормализация (IQR и Clip)", variable=norm_var, bootstyle="info")
chk_norm.pack(side=tk.LEFT, padx=25)

btn_update = tb.Button(top_frame, text="⟳ Обновить", command=update_plot, bootstyle="primary", width=14)
btn_update.pack(side=tk.LEFT, padx=10)

btn_export = tb.Button(top_frame, text="💾 Экспорт", command=export_plot, bootstyle="success", width=14)
btn_export.pack(side=tk.RIGHT, padx=10)

# 2. ЗАТЕМ ФИКСИРУЕМ НИЖНЮЮ ПАНЕЛЬ С КНОПКАМИ ГРАФИКОВ
bottom_frame = tb.Frame(root)
bottom_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=15, pady=(5, 15))

btn_container = tb.Frame(bottom_frame)
btn_container.pack(anchor=tk.CENTER)

# Уменьшена ширина кнопок (width=22), чтобы они гарантированно влезли в экран
btn_style = {"width": 22, "bootstyle": "secondary-outline"}

tb.Button(btn_container, text="📈 Тренд высоты", command=lambda: set_chart("line"), **btn_style).pack(side=tk.LEFT,
                                                                                                     padx=10, pady=5)
tb.Button(btn_container, text="🔋 Батарея по зонам", command=lambda: set_chart("bar"), **btn_style).pack(side=tk.LEFT,
                                                                                                        padx=10, pady=5)
tb.Button(btn_container, text="🎯 Высота vs GPS", command=lambda: set_chart("scatter"), **btn_style).pack(side=tk.LEFT,
                                                                                                         padx=10,
                                                                                                         pady=5)
tb.Button(btn_container, text="🔥 Корреляция", command=lambda: set_chart("heatmap"), **btn_style).pack(side=tk.LEFT,
                                                                                                      padx=10, pady=5)

# 3. В КОНЦЕ РАСТЯГИВАЕМ ГРАФИК В ОСТАВШЕЕСЯ ПРОСТРАНСТВО
plot_frame = tb.Frame(root)
plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=15, pady=10)

canvas = FigureCanvasTkAgg(fig, master=plot_frame)
canvas_widget = canvas.get_tk_widget()
canvas_widget.pack(fill=tk.BOTH, expand=True)

toolbar = NavigationToolbar2Tk(canvas, plot_frame)
toolbar.update()
toolbar.configure(background='#F5F5F5')
for button in toolbar.winfo_children():
    button.configure(background='#F5F5F5', highlightbackground='#F5F5F5')

update_plot()
root.mainloop()