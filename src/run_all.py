"""Ejecuta todo el pipeline en orden: python -m src.run_all"""
from src.business import run_business
from src.config import load_config
from src.data_prep import run_cleaning, run_split
from src.eda import run_eda
from src.segmentation import run_segmentation
from src.train import run_supervised


def main():
    cfg = load_config()
    print("1/6 Limpieza");           run_cleaning(cfg)
    print("2/6 División train/test"); run_split(cfg)
    print("3/6 EDA");                run_eda(cfg)
    print("4/6 Modelos supervisados"); run_supervised(cfg, verbose=False)
    print("5/6 Segmentación K-Means"); run_segmentation(cfg, verbose=False)
    print("6/6 Negocio");            run_business(cfg, verbose=False)
    print("Listo. Resultados en reports/tablas, images y models.")


if __name__ == "__main__":
    main()
