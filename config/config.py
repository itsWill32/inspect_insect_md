# ================================================================
# ⚙️ CONFIGURACIÓN - Detector de Insectos UPChiapas
# ================================================================

import os
from pathlib import Path


class Config:
    """Configuración principal del proyecto"""

    # ================================================================
    # RUTAS DEL PROYECTO
    # ================================================================

    # Directorio base del proyecto
    BASE_DIR = Path(__file__).parent.parent

    # Directorios principales
    MODELS_DIR = BASE_DIR / "models"
    UPLOADS_DIR = BASE_DIR / "uploads"
    OUTPUTS_DIR = BASE_DIR / "outputs"
    SAMPLE_DATA_DIR = BASE_DIR / "sample_data"

    # Subdirectorios
    UPLOAD_IMAGES_DIR = UPLOADS_DIR / "images"
    UPLOAD_VIDEOS_DIR = UPLOADS_DIR / "videos"
    OUTPUT_IMAGES_DIR = OUTPUTS_DIR / "images"
    OUTPUT_VIDEOS_DIR = OUTPUTS_DIR / "videos"
    EXPORTS_DIR = OUTPUTS_DIR / "exports"

    # ================================================================
    # MODELOS
    # ================================================================

    # Modelo personalizado (insectos)
    CUSTOM_MODEL_PATH = MODELS_DIR / "trained_insect_detector.pt"
    MODEL_INFO_PATH = MODELS_DIR / "model_info.json"

    # Modelos preentrenados (se descargan automáticamente)
    PRETRAINED_MODELS = {
        "yolov8n": "yolov8n.pt",  # Nano - rápido
        "yolov8s": "yolov8s.pt",  # Small - balance
        "yolov8m": "yolov8m.pt",  # Medium - precisión
        "yolov8l": "yolov8l.pt",  # Large - alta precisión
    }

    # ================================================================
    # CONFIGURACIÓN DE DETECCIÓN
    # ================================================================

    # Umbrales de confianza
    DEFAULT_CONFIDENCE = 0.25
    MIN_CONFIDENCE = 0.1
    MAX_CONFIDENCE = 1.0

    # Umbrales IoU
    DEFAULT_IOU = 0.45
    MIN_IOU = 0.1
    MAX_IOU = 1.0

    # Tamaños de imagen
    DEFAULT_IMG_SIZE = 640
    SUPPORTED_IMG_SIZES = [320, 416, 512, 640, 832, 1024]

    # Máximo de detecciones por imagen
    MAX_DETECTIONS = 1000

    # ================================================================
    # CONFIGURACIÓN DE GRADIO
    # ================================================================

    # Configuración del servidor
    SERVER_HOST = "127.0.0.1"
    SERVER_PORT = 7860
    SHARE_GRADIO = False
    DEBUG_MODE = True

    # Límites de archivos
    MAX_FILE_SIZE_MB = 50
    MAX_VIDEO_DURATION_SEC = 300  # 5 minutos

    # Formatos soportados
    SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]
    SUPPORTED_VIDEO_FORMATS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]

    # ================================================================
    # CONFIGURACIÓN DE EXPORTACIÓN
    # ================================================================

    # Formatos de exportación
    EXPORT_FORMATS = ["CSV", "JSON", "Excel"]

    # Configuración CSV
    CSV_SEPARATOR = ","
    CSV_ENCODING = "utf-8"

    # ================================================================
    # CLASES DE INSECTOS (desde tu modelo)
    # ================================================================

    INSECT_CLASSES = [
        "army worm",
        "legume blister beetle",
        "red spider",
        "rice gall midge",
        "rice leaf roller",
        "rice leafhopper",
        "rice water weevil",
        "wheat phloeothrips",
        "white backed plant hopper",
        "yellow rice borer"
    ]

    # ================================================================
    # CONFIGURACIÓN DE COLORES
    # ================================================================

    # Colores para bounding boxes (BGR para OpenCV)
    DETECTION_COLORS = [
        (255, 0, 0),  # Rojo
        (0, 255, 0),  # Verde
        (0, 0, 255),  # Azul
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Amarillo
        (128, 0, 128),  # Púrpura
        (255, 165, 0),  # Naranja
        (0, 128, 0),  # Verde oscuro
        (128, 128, 128),  # Gris
    ]

    # ================================================================
    # CONFIGURACIÓN DE LOGGING
    # ================================================================

    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # ================================================================
    # MENSAJES DE LA APLICACIÓN
    # ================================================================

    MESSAGES = {
        "welcome": "🐛 Detector de Insectos - Universidad Politécnica de Chiapas",
        "upload_success": "✅ Archivo cargado exitosamente",
        "detection_success": "🎯 Detección completada",
        "export_success": "📊 Datos exportados exitosamente",
        "error_model": "❌ Error: Modelo no encontrado",
        "error_file": "❌ Error: Archivo no válido",
        "processing": "🔄 Procesando...",
    }

    # ================================================================
    # MÉTODOS DE CONFIGURACIÓN
    # ================================================================

    @classmethod
    def setup_directories(cls):
        """Crear directorios necesarios"""
        directories = [
            cls.MODELS_DIR,
            cls.UPLOADS_DIR,
            cls.OUTPUTS_DIR,
            cls.UPLOAD_IMAGES_DIR,
            cls.UPLOAD_VIDEOS_DIR,
            cls.OUTPUT_IMAGES_DIR,
            cls.OUTPUT_VIDEOS_DIR,
            cls.EXPORTS_DIR,
            cls.SAMPLE_DATA_DIR,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

        print("✅ Directorios configurados correctamente")

    @classmethod
    def validate_model_files(cls):
        """Validar que los archivos del modelo existen"""
        if not cls.CUSTOM_MODEL_PATH.exists():
            print(f"⚠️ Modelo personalizado no encontrado: {cls.CUSTOM_MODEL_PATH}")
            return False

        if not cls.MODEL_INFO_PATH.exists():
            print(f"⚠️ Información del modelo no encontrada: {cls.MODEL_INFO_PATH}")

        print("✅ Archivos del modelo encontrados")
        return True

    @classmethod
    def get_model_info(cls):
        """Obtener información del modelo personalizado"""
        try:
            import json
            with open(cls.MODEL_INFO_PATH, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ Error leyendo info del modelo: {e}")
            return None