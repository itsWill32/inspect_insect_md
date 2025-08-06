import os
import shutil
import hashlib
from pathlib import Path
from typing import Union, List, Tuple, Optional
from datetime import datetime
import logging

import numpy as np

from config.config import Config

logger = logging.getLogger(__name__)

class FileUtils:

    @staticmethod
    def validate_image_file(file_path: Union[str, Path]) -> bool:
        try:
            file_path = Path(file_path)

            if not file_path.exists():
                logger.warning(f"Archivo no existe: {file_path}")
                return False

            if file_path.suffix.lower() not in Config.SUPPORTED_IMAGE_FORMATS:
                logger.warning(f"Formato no soportado: {file_path.suffix}")
                return False

            size_mb = file_path.stat().st_size / (1024 * 1024)
            if size_mb > Config.MAX_FILE_SIZE_MB:
                logger.warning(f"Archivo muy grande: {size_mb:.1f}MB > {Config.MAX_FILE_SIZE_MB}MB")
                return False

            logger.info(f"Imagen válida: {file_path.name} ({size_mb:.1f}MB)")
            return True

        except Exception as e:
            logger.error(f"Error validando imagen: {e}")
            return False

    @staticmethod
    def validate_video_file(file_path: Union[str, Path]) -> bool:
        try:
            file_path = Path(file_path)

            if not file_path.exists():
                logger.warning(f"Archivo no existe: {file_path}")
                return False

            if file_path.suffix.lower() not in Config.SUPPORTED_VIDEO_FORMATS:
                logger.warning(f"Formato no soportado: {file_path.suffix}")
                return False

            size_mb = file_path.stat().st_size / (1024 * 1024)
            if size_mb > Config.MAX_FILE_SIZE_MB:
                logger.warning(f"Archivo muy grande: {size_mb:.1f}MB > {Config.MAX_FILE_SIZE_MB}MB")
                return False

            logger.info(f"Video válido: {file_path.name} ({size_mb:.1f}MB)")
            return True

        except Exception as e:
            logger.error(f"Error validando video: {e}")
            return False

    @staticmethod
    def copy_file_to_uploads(file_path: Union[str, Path], file_type: str = "image") -> Path:
        try:
            source_path = Path(file_path)

            if file_type == "image":
                dest_dir = Config.UPLOAD_IMAGES_DIR
            elif file_type == "video":
                dest_dir = Config.UPLOAD_VIDEOS_DIR
            else:
                raise ValueError(f"Tipo de archivo no válido: {file_type}")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest_name = f"{timestamp}_{source_path.name}"
            dest_path = dest_dir / dest_name

            shutil.copy2(source_path, dest_path)

            logger.info(f"Archivo copiado: {dest_path}")
            return dest_path

        except Exception as e:
            logger.error(f"Error copiando archivo: {e}")
            raise

    @staticmethod
    def generate_output_filename(original_path: Union[str, Path],
                                 suffix: str = "detected",
                                 extension: Optional[str] = None) -> str:
        original_path = Path(original_path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        ext = extension if extension else original_path.suffix

        return f"{original_path.stem}_{suffix}_{timestamp}{ext}"

    @staticmethod
    def clean_temp_files(directory: Union[str, Path], max_age_hours: int = 24):
        try:
            directory = Path(directory)
            if not directory.exists():
                return

            current_time = datetime.now().timestamp()
            max_age_seconds = max_age_hours * 3600
            cleaned_count = 0

            for file_path in directory.iterdir():
                if file_path.is_file():
                    file_age = current_time - file_path.stat().st_mtime
                    if file_age > max_age_seconds:
                        file_path.unlink()
                        cleaned_count += 1

            if cleaned_count > 0:
                logger.info(f"Limpiados {cleaned_count} archivos temporales de {directory}")

        except Exception as e:
            logger.error(f"Error limpiando archivos temporales: {e}")


class ImageUtils:

    @staticmethod
    def get_image_info(image_path: Union[str, Path]) -> dict:
        try:
            import cv2

            image_path = Path(image_path)
            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(f"No se pudo leer la imagen: {image_path}")

            height, width, channels = image.shape
            size_mb = image_path.stat().st_size / (1024 * 1024)

            info = {
                'filename': image_path.name,
                'path': str(image_path),
                'width': width,
                'height': height,
                'channels': channels,
                'size_mb': round(size_mb, 2),
                'format': image_path.suffix.upper().replace('.', ''),
                'aspect_ratio': round(width / height, 2)
            }

            return info

        except Exception as e:
            logger.error(f"Error obteniendo info de imagen: {e}")
            return {}

    @staticmethod
    def resize_image_if_needed(image_path: Union[str, Path],
                               max_dimension: int = 1920) -> Path:
        try:
            import cv2

            image_path = Path(image_path)
            image = cv2.imread(str(image_path))

            if image is None:
                return image_path

            height, width = image.shape[:2]

            if max(height, width) <= max_dimension:
                return image_path

            if width > height:
                new_width = max_dimension
                new_height = int((height * max_dimension) / width)
            else:
                new_height = max_dimension
                new_width = int((width * max_dimension) / height)

            resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

            resized_path = image_path.parent / f"resized_{image_path.name}"
            cv2.imwrite(str(resized_path), resized)

            logger.info(f"Imagen redimensionada: {width}x{height} → {new_width}x{new_height}")
            return resized_path

        except Exception as e:
            logger.error(f"Error redimensionando imagen: {e}")
            return image_path


class VideoUtils:

    @staticmethod
    def get_video_info(video_path: Union[str, Path]) -> dict:
        try:
            import cv2

            video_path = Path(video_path)
            cap = cv2.VideoCapture(str(video_path))

            if not cap.isOpened():
                raise ValueError(f"No se pudo abrir el video: {video_path}")

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0
            size_mb = video_path.stat().st_size / (1024 * 1024)

            cap.release()

            info = {
                'filename': video_path.name,
                'path': str(video_path),
                'width': width,
                'height': height,
                'fps': round(fps, 2),
                'frame_count': frame_count,
                'duration_seconds': round(duration, 2),
                'duration_formatted': f"{int(duration // 60):02d}:{int(duration % 60):02d}",
                'size_mb': round(size_mb, 2),
                'format': video_path.suffix.upper().replace('.', '')
            }

            return info

        except Exception as e:
            logger.error(f"Error obteniendo info de video: {e}")
            return {}

    @staticmethod
    def extract_frames(video_path: Union[str, Path],
                       output_dir: Union[str, Path],
                       frame_interval: int = 30) -> List[Path]:
        try:
            import cv2

            video_path = Path(video_path)
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise ValueError(f"No se pudo abrir el video: {video_path}")

            frame_paths = []
            frame_count = 0
            saved_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count % frame_interval == 0:
                    frame_filename = f"frame_{saved_count:06d}.jpg"
                    frame_path = output_dir / frame_filename

                    cv2.imwrite(str(frame_path), frame)
                    frame_paths.append(frame_path)
                    saved_count += 1

                frame_count += 1

            cap.release()

            logger.info(f"Extraídos {len(frame_paths)} frames de {video_path.name}")
            return frame_paths

        except Exception as e:
            logger.error(f"Error extrayendo frames: {e}")
            return []


class DataUtils:

    @staticmethod
    def calculate_file_hash(file_path: Union[str, Path]) -> str:
        try:
            hash_md5 = hashlib.md5()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()

        except Exception as e:
            logger.error(f"Error calculando hash: {e}")
            return ""

    @staticmethod
    def format_bytes(bytes_value: int) -> str:
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if bytes_value < 1024.0:
                return f"{bytes_value:.1f} {unit}"
            bytes_value /= 1024.0
        return f"{bytes_value:.1f} PB"

    @staticmethod
    def create_detection_report(detection_data: dict, output_path: Union[str, Path]) -> str:
        try:
            html_content = f"""
            <!DOCTYPE html>
            <html lang="es">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Reporte de Detección - UPChiapas</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    .header {{ background-color: #2c3e50; color: white; padding: 20px; border-radius: 8px; }}
                    .summary {{ background-color: #ecf0f1; padding: 15px; margin: 20px 0; border-radius: 8px; }}
                    .detections {{ margin: 20px 0; }}
                    .detection-item {{ border: 1px solid #bdc3c7; margin: 10px 0; padding: 10px; border-radius: 5px; }}
                    .class-counts {{ display: flex; flex-wrap: wrap; gap: 10px; }}
                    .class-count {{ background-color: #3498db; color: white; padding: 8px 12px; border-radius: 5px; }}
                    table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #f2f2f2; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>🐛 Reporte de Detección de Insectos</h1>
                    <p>Universidad Politécnica de Chiapas</p>
                </div>

                <div class="summary">
                    <h2>📊 Resumen</h2>
                    <p><strong>Archivo:</strong> {Path(detection_data['image_path']).name}</p>
                    <p><strong>Fecha:</strong> {detection_data['timestamp']}</p>
                    <p><strong>Tipo:</strong> {detection_data['detection_type'].upper()}</p>
                    <p><strong>Total Detecciones:</strong> {detection_data['total_detections']}</p>
                </div>

                <div class="class-counts">
                    <h3>🏷️ Detecciones por Clase</h3>
                    <div class="class-counts">
            """

            for class_name, count in detection_data['class_counts'].items():
                percentage = (count / detection_data['total_detections']) * 100 if detection_data[
                                                                                       'total_detections'] > 0 else 0
                html_content += f'<div class="class-count">{class_name}: {count} ({percentage:.1f}%)</div>'

            html_content += """
                    </div>
                </div>

                <div class="detections">
                    <h3>📋 Detecciones Detalladas</h3>
                    <table>
                        <tr>
                            <th>ID</th>
                            <th>Clase</th>
                            <th>Confianza</th>
                            <th>X1</th>
                            <th>Y1</th>
                            <th>X2</th>
                            <th>Y2</th>
                            <th>Centro X</th>
                            <th>Centro Y</th>
                        </tr>"""

            for i, detection in enumerate(detection_data['detections'], 1):
                html_content += f"""
                        <tr>
                            <td>{i}</td>
                            <td>{detection['class_name']}</td>
                            <td>{detection['confidence']:.3f}</td>
                            <td>{detection['bbox']['x1']:.1f}</td>
                            <td>{detection['bbox']['y1']:.1f}</td>
                            <td>{detection['bbox']['x2']:.1f}</td>
                            <td>{detection['bbox']['y2']:.1f}</td>
                            <td>{detection['bbox']['center_x']:.1f}</td>
                            <td>{detection['bbox']['center_y']:.1f}</td>
                        </tr>"""

            html_content += """
                    </table>
                </div>

                <div class="footer">
                    <p><em>Reporte generado por el Sistema de Detección de Insectos - UPChiapas</em></p>
                    <p><em>Fecha de generación: """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """</em></p>
                </div>
            </body>
            </html>"""

            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)

            logger.info(f"Reporte HTML generado: {output_path}")
            return str(output_path)

        except Exception as e:
            logger.error(f"Error generando reporte HTML: {e}")
            raise


class GradioUtils:

    @staticmethod
    def format_confidence_display(confidence: float) -> str:
        return f"{confidence:.1%}"

    @staticmethod
    def create_class_distribution_plot(class_counts: dict, title: str = "Distribución de Clases") -> str:
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')

            if not class_counts:
                return None

            classes = list(class_counts.keys())
            counts = list(class_counts.values())

            plt.figure(figsize=(12, 6))
            bars = plt.bar(classes, counts, color='steelblue', alpha=0.7)

            plt.title(title, fontsize=16, fontweight='bold')
            plt.xlabel('Clases', fontsize=12)
            plt.ylabel('Cantidad', fontsize=12)
            plt.xticks(rotation=45, ha='right')

            for bar, count in zip(bars, counts):
                plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                         str(count), ha='center', va='bottom', fontweight='bold')

            plt.tight_layout()

            plot_path = Config.OUTPUTS_DIR / f"class_distribution_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            logger.info(f"Gráfico generado: {plot_path}")
            return str(plot_path)

        except Exception as e:
            logger.error(f"Error generando gráfico: {e}")
            return None

    @staticmethod
    def create_confidence_histogram(detections: list, title: str = "Distribución de Confianza") -> str:
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')

            if not detections:
                return None

            confidences = [det['confidence'] for det in detections]

            plt.figure(figsize=(10, 6))
            plt.hist(confidences, bins=20, color='lightcoral', alpha=0.7, edgecolor='black')

            plt.title(title, fontsize=16, fontweight='bold')
            plt.xlabel('Confianza', fontsize=12)
            plt.ylabel('Frecuencia', fontsize=12)
            plt.grid(True, alpha=0.3)

            mean_conf = np.mean(confidences)
            plt.axvline(mean_conf, color='red', linestyle='--', linewidth=2,
                        label=f'Media: {mean_conf:.3f}')
            plt.legend()

            plt.tight_layout()

            plot_path = Config.OUTPUTS_DIR / f"confidence_histogram_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            logger.info(f"Histograma generado: {plot_path}")
            return str(plot_path)

        except Exception as e:
            logger.error(f"Error generando histograma: {e}")
            return None

    @staticmethod
    def format_detection_table(detections: list) -> str:
        if not detections:
            return "<p>No se encontraron detecciones</p>"

        html = """
        <table style="width:100%; border-collapse: collapse;">
            <tr style="background-color: #f2f2f2;">
                <th style="border: 1px solid #ddd; padding: 8px;">ID</th>
                <th style="border: 1px solid #ddd; padding: 8px;">Clase</th>
                <th style="border: 1px solid #ddd; padding: 8px;">Confianza</th>
                <th style="border: 1px solid #ddd; padding: 8px;">Coordenadas</th>
            </tr>
        """

        for i, detection in enumerate(detections, 1):
            bbox = detection['bbox']
            coords = f"({bbox['x1']:.0f}, {bbox['y1']:.0f}) - ({bbox['x2']:.0f}, {bbox['y2']:.0f})"

            html += f"""
            <tr>
                <td style="border: 1px solid #ddd; padding: 8px;">{i}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{detection['class_name']}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{detection['confidence']:.3f}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{coords}</td>
            </tr>
            """

        html += "</table>"
        return html


class ProjectSetup:

    @staticmethod
    def create_project_structure():
        logger.info("Verificando la estructura de directorios del proyecto...")

        try:
            Config.setup_directories()

            logger.info("Estructura de directorios verificada correctamente")

        except Exception as e:
            logger.error(f"Error creando la estructura de directorios: {e}")
            raise

    @staticmethod
    def check_dependencies() -> bool:
        logger.info("Verificando dependencias...")

        required_packages = [
            'ultralytics',
            'cv2',
            'gradio',
            'pandas',
            'matplotlib',
            'numpy',
            'PIL'
        ]

        missing_packages = []
        package_map = {
            'cv2': 'opencv-python',
            'PIL': 'Pillow'
        }

        for package in required_packages:
            try:
                __import__(package)
            except ImportError:
                missing_packages.append(package_map.get(package, package))

        if missing_packages:
            logger.error(f"Faltan dependencias: {', '.join(missing_packages)}")
            logger.info("Ejecuta: pip install -r requirements.txt")
            return False

        logger.info("Todas las dependencias están instaladas")
        return True

    @staticmethod
    def validate_setup() -> bool:
        logger.info("Validando configuración del proyecto...")

        issues = []

        required_dirs = [
            Config.MODELS_DIR,
            Config.UPLOADS_DIR,
            Config.OUTPUTS_DIR,
            Config.SAMPLE_DATA_DIR
        ]

        for directory in required_dirs:
            if not directory.exists():
                issues.append(f"Directorio faltante: {directory}")

        if not Config.CUSTOM_MODEL_PATH.exists():
            issues.append(f"Modelo personalizado faltante: {Config.CUSTOM_MODEL_PATH}")

        if not ProjectSetup.check_dependencies():
            issues.append("Dependencias faltantes")

        if issues:
            logger.error("Problemas encontrados:")
            for issue in issues:
                logger.error(f"  - {issue}")
            return False

        logger.info("Configuración del proyecto válida")
        return True