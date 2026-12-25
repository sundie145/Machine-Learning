from plot_data import plot_data
from decision_tree import train_baseline
from fine_tune import fine_tune
from dt_test import test_models
if __name__=='__main__':
    plot_data()
    train_baseline()
    fine_tune()
    test_models()
    print('Done. See result_csv/, result_plot/, model/')
