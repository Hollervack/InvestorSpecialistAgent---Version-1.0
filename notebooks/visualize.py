import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/googl_processed.csv",
                 index_col="Date", parse_dates=True)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# --- Gráfico 1: Precio + Bollinger ---
ax1.plot(df["Close"], label="Precio", color="blue")
ax1.plot(df["MA20"], label="MA20", color="orange", linestyle="--")
ax1.plot(df["BB_upper"], label="Banda superior", color="red", linestyle=":")
ax1.plot(df["BB_lower"], label="Banda inferior", color="green", linestyle=":")
ax1.fill_between(df.index,
                 df["BB_upper"],
                 df["BB_lower"],
                 alpha=0.1,
                 color="gray")
ax1.set_title("GOOGL - Precio y Bandas de Bollinger")
ax1.legend()
ax1.grid(True)

# --- Gráfico 2: RSI ---
ax2.plot(df["RSI"], label="RSI", color="purple")
ax2.axhline(70, color="red", linestyle="--", label="Sobrecompra (70)")
ax2.axhline(30, color="green", linestyle="--", label="Sobreventa (30)")
ax2.set_title("RSI")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig("data/processed/googl_chart.png")
plt.show()
print("✅ Gráfica guardada!")
