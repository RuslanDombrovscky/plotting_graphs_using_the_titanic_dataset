import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

sns.set_style("whitegrid")
df = pd.read_csv("titanic.csv")

# --- та же модель, что и в задании 5 ---
X = df[["sex", "age", "fare"]].copy()
y = df["survived"]
X["sex"] = X["sex"].map({"male": 0, "female": 1})
X["age"] = X["age"].fillna(X["age"].median())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
y_pred = model.predict(X_test)

# 1) Основные характеристики
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes[0,0].bar(["Погибли","Выжили"], df["survived"].value_counts().values, color=["#e76f51","#2a9d8f"])
axes[0,1].hist(df["age"].dropna(), bins=30, color="#457b9d")
axes[1,0].bar(["1 класс","2 класс","3 класс"], df["pclass"].value_counts().sort_index().values)
axes[1,1].hist(df["fare"], bins=40, color="#8e7dbe")
plt.tight_layout(); plt.savefig("overview.png", dpi=150); plt.close()

# 2) Диаграмма рассеяния: возраст против цены билета
for val, col in [(1, "#2a9d8f"), (0, "#e76f51")]:
    sub = df[df["survived"] == val]
    plt.scatter(sub["age"], sub["fare"], s=28, alpha=0.6, c=col,
                label="Выжили" if val else "Погибли")
plt.xlabel("Возраст"); plt.ylabel("Цена билета"); plt.legend()
plt.savefig("scatter.png", dpi=150, bbox_inches="tight"); plt.close()

# 3) Столбчатая диаграмма выживаемости
gp = df.groupby("sex")["survived"].mean() * 100
plt.bar(["Мужчины","Женщины"], gp.loc[["male","female"]], color=["#e76f51","#2a9d8f"])
plt.ylabel("Доля выживших, %")
plt.savefig("bar_survival.png", dpi=150, bbox_inches="tight"); plt.close()

# 3b) Класс x пол
pt = df.pivot_table(index="pclass", columns="sex", values="survived", aggfunc="mean") * 100
x = np.arange(3); w = 0.35
plt.bar(x - w/2, pt["male"], w, label="Мужчины", color="#e76f51")
plt.bar(x + w/2, pt["female"], w, label="Женщины", color="#2a9d8f")
plt.xticks(x, ["1 класс","2 класс","3 класс"]); plt.legend()
plt.savefig("bar_survival_cross.png", dpi=150, bbox_inches="tight"); plt.close()

# 4) Боксплот возраста по исходу
plt.boxplot([df.loc[df["survived"]==0, "age"].dropna(),
             df.loc[df["survived"]==1, "age"].dropna()],
            tick_labels=["Погибли","Выжили"], patch_artist=True)
plt.ylabel("Возраст")
plt.savefig("boxplot_age.png", dpi=150, bbox_inches="tight"); plt.close()

# 5) Круговая диаграмма по полу
sx = df["sex"].value_counts()
plt.pie(sx, labels=["Мужчины","Женщины"], autopct="%1.1f%%",
        colors=["#e76f51","#2a9d8f"])
plt.savefig("pie.png", dpi=150, bbox_inches="tight"); plt.close()

# 6) Визуализация дерева решений
fig, ax = plt.subplots(figsize=(17, 7.5))
plot_tree(model, feature_names=["sex","age","fare"],
          class_names=["Погибли","Выжили"], filled=True, rounded=True,
          fontsize=9, proportion=True, ax=ax)
plt.savefig("tree.png", dpi=150, bbox_inches="tight"); plt.close()