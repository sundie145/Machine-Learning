from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from data_loader import load_data

OUT = Path(__file__).resolve().parent / 'outputs'

def run_comparison():
    _, (X_trainval, X_test, y_trainval, y_test) = load_data()
    X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=.25, random_state=42, stratify=y_trainval)
    ks = list(range(1, 22, 2))
    val_scores = []
    for k in ks:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        m.fit(X_train, y_train)
        val_scores.append(f1_score(y_val, m.predict(X_val), average='macro'))
    best = ks[int(np.argmax(val_scores))]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ks, np.array(val_scores)*100, 'o-')
    ax.axvline(best, color='gray', linestyle='--', label=f'Best K = {best}')
    ax.set(xlabel='Number of neighbors (K)', ylabel='Validation macro F1 (%)', title='K selection on validation data')
    ax.set_xticks(ks)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'03_k_selection_validation.png', dpi=160)
    plt.close(fig)

    models = {f'KNN K={k}': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)) for k in [3, 5, 7]}
    models['Majority baseline'] = DummyClassifier(strategy='most_frequent')
    rows, preds = [], {}
    for name, m in models.items():
        m.fit(X_trainval, y_trainval)
        pred = m.predict(X_test)
        preds[name] = pred
        rows.append({'model': name, 'accuracy': accuracy_score(y_test, pred), 'macro_f1': f1_score(y_test, pred, average='macro')})
    results = pd.DataFrame(rows)
    results.to_csv(OUT/'model_comparison.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x, w = np.arange(len(results)), .36
    for offset, col, label in [(-w/2, 'accuracy', 'Accuracy'), (w/2, 'macro_f1', 'Macro F1')]:
        bars = ax.bar(x+offset, results[col]*100, w, label=label)
        ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9)
    ax.set_xticks(x, results.model, rotation=12)
    ax.set_ylim(0, 110)
    ax.set_ylabel('Test score (%)')
    ax.set_title('EEG Eye State: KNN and majority baseline')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'04_model_comparison.png', dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (name, pred) in zip(axs.flat, preds.items()):
        cm = confusion_matrix(y_test, pred, labels=[0, 1], normalize='true')*100
        im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=100)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f'{v:.1f}%', ha='center', va='center', color='white' if v>55 else 'black')
        ax.set_xticks([0, 1], ['Open', 'Closed'])
        ax.set_yticks([0, 1], ['Open', 'Closed'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(name)
    fig.suptitle('Test confusion matrices: KNN versus baseline')
    fig.subplots_adjust(left=.1, right=.95, top=.88, bottom=.08, wspace=.35, hspace=.55)
    fig.savefig(OUT/'05_confusion_comparison.png', dpi=160)
    plt.close(fig)
    print('Validation best K:', best)
    print(results.to_string(index=False))

if __name__ == '__main__':
    run_comparison()
