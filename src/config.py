"""Carga de configuración y utilidades de rutas."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "config.yaml"


def load_config(path=None):
    """Lee config/config.yaml y devuelve un diccionario."""
    with open(path or CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)


def ruta(cfg, clave):
    """Ruta absoluta de una entrada de `rutas` del config."""
    return ROOT / cfg["rutas"][clave]


def carpeta_tablas(cfg, subcarpeta):
    """Carpeta de tablas (se crea si no existe), p. ej. reports/tablas/modelado."""
    carpeta = ruta(cfg, "tablas") / subcarpeta
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


def carpeta_imagenes(cfg):
    carpeta = ruta(cfg, "imagenes")
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


def carpeta_modelos(cfg):
    carpeta = ruta(cfg, "modelos")
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


def columnas_modelo(cfg):
    """Predictores: numéricos + categóricos (sin id ni objetivo)."""
    return list(cfg["datos"]["numericas"]) + list(cfg["datos"]["categoricas"])
