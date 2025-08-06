
import logging
from src.gradio_app import GradioInterface
from config.config import Config
from src.utils import ProjectSetup

logging.basicConfig(level=Config.LOG_LEVEL, format=Config.LOG_FORMAT)
logger = logging.getLogger(__name__)


def main():
    """Función principal para configurar y lanzar la aplicación."""

    logger.info("================================================================")
    logger.info("🐛 INICIANDO DETECTOR DE INSECTOS ")
    logger.info("================================================================")

    try:
        logger.info("Verificando estructura de directorios...")
        ProjectSetup.create_project_structure()

        if not ProjectSetup.validate_setup():
            logger.error("La validación del proyecto falló. Revisa los mensajes anteriores.")
            logger.error(
                "Asegúrate de que el modelo 'trained_insect_detector.pt' y 'model_info.json' están en la carpeta 'models/'.")
            return

        logger.info("Creando la interfaz de Gradio...")
        app_interface = GradioInterface()

        logger.info(f"Lanzando la aplicación en http://{Config.SERVER_HOST}:{Config.SERVER_PORT}")
        app_interface.launch(
            share=Config.SHARE_GRADIO,
            debug=Config.DEBUG_MODE
        )

    except ImportError as e:
        logger.error(f"❌ Error de importación: {e}")
        logger.error(
            "Parece que faltan algunas dependencias. Ejecuta 'pip install -r requirements.txt' para instalarlas.")
    except Exception as e:
        logger.error(f"❌ Ocurrió un error inesperado al lanzar la aplicación: {e}", exc_info=True)


if __name__ == "__main__":
    main()