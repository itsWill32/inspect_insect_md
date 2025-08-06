import cv2
import numpy as np
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from datetime import datetime
import logging

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics no instalado. Ejecuta: pip install ultralytics")
    raise

from config.config import Config

logging.basicConfig(level=Config.LOG_LEVEL, format=Config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class InsectDetector:

    def __init__(self):
        logger.info("Inicializando Detector de Insectos...")

        Config.setup_directories()

        self.custom_model = None
        self.pretrained_model = None
        self.model_info = None

        self._load_models()

        self.detection_history = []

        logger.info("Detector inicializado correctamente")

    def _load_models(self):
        try:
            if Config.CUSTOM_MODEL_PATH.exists():
                logger.info(f"Cargando modelo personalizado: {Config.CUSTOM_MODEL_PATH}")
                self.custom_model = YOLO(str(Config.CUSTOM_MODEL_PATH))
                logger.info("Modelo personalizado cargado")

                self.model_info = Config.get_model_info()
                if self.model_info:
                    logger.info(f"Modelo: {self.model_info.get('model_type', 'Desconocido')}")
            else:
                logger.warning("Modelo personalizado no encontrado")

            logger.info("Cargando modelo preentrenado YOLOv8n...")
            self.pretrained_model = YOLO('yolov8n.pt')
            logger.info("Modelo preentrenado cargado")

        except Exception as e:
            logger.error(f"Error cargando modelos: {e}")
            raise

    def detect_insects(self,
                       image_path: Union[str, Path],
                       confidence: float = Config.DEFAULT_CONFIDENCE,
                       iou_threshold: float = Config.DEFAULT_IOU,
                       img_size: int = Config.DEFAULT_IMG_SIZE) -> Dict:
        if self.custom_model is None:
            raise ValueError("Modelo personalizado no disponible")

        logger.info(f"Detectando insectos en: {image_path}")

        try:
            results = self.custom_model(
                str(image_path),
                conf=confidence,
                iou=iou_threshold,
                imgsz=img_size,
                verbose=False
            )

            detection_data = self._process_detection_results(
                results, image_path, "insects"
            )

            logger.info(f"Detectados {detection_data['total_detections']} insectos")
            return detection_data

        except Exception as e:
            logger.error(f"Error en detección de insectos: {e}")
            raise

    def detect_objects(self,
                       image_path: Union[str, Path],
                       confidence: float = Config.DEFAULT_CONFIDENCE,
                       iou_threshold: float = Config.DEFAULT_IOU,
                       img_size: int = Config.DEFAULT_IMG_SIZE) -> Dict:
        if self.pretrained_model is None:
            raise ValueError("Modelo preentrenado no disponible")

        logger.info(f"Detectando objetos en: {image_path}")

        try:
            results = self.pretrained_model(
                str(image_path),
                conf=confidence,
                iou=iou_threshold,
                imgsz=img_size,
                verbose=False
            )

            detection_data = self._process_detection_results(
                results, image_path, "objects"
            )

            logger.info(f"Detectados {detection_data['total_detections']} objetos")
            return detection_data

        except Exception as e:
            logger.error(f"Error en detección de objetos: {e}")
            raise

    def _process_detection_results(self, results, image_path: Union[str, Path], detection_type: str) -> Dict:
        detections = []
        class_counts = {}

        if detection_type == "insects" and self.model_info:
            class_names = self.model_info.get('classes', Config.INSECT_CLASSES)
        else:
            class_names = results[0].names if results else {}

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    xyxy = box.xyxy[0].tolist()

                    if isinstance(class_names, dict):
                        class_name = class_names.get(class_id, f"clase_{class_id}")
                    elif isinstance(class_names, list) and class_id < len(class_names):
                        class_name = class_names[class_id]
                    else:
                        class_name = f"clase_{class_id}"

                    detection = {
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': confidence,
                        'bbox': {
                            'x1': xyxy[0],
                            'y1': xyxy[1],
                            'x2': xyxy[2],
                            'y2': xyxy[3],
                            'width': xyxy[2] - xyxy[0],
                            'height': xyxy[3] - xyxy[1],
                            'center_x': (xyxy[0] + xyxy[2]) / 2,
                            'center_y': (xyxy[1] + xyxy[3]) / 2
                        }
                    }

                    detections.append(detection)

                    if class_name in class_counts:
                        class_counts[class_name] += 1
                    else:
                        class_counts[class_name] = 1

        detection_data = {
            'timestamp': datetime.now().isoformat(),
            'image_path': str(image_path),
            'detection_type': detection_type,
            'total_detections': len(detections),
            'detections': detections,
            'class_counts': class_counts,
            'class_names': class_names if isinstance(class_names, list) else list(
                class_names.values()) if class_names else [],
            'model_info': {
                'type': detection_type,
                'confidence_threshold': results[0].speed if results else None
            }
        }

        self.detection_history.append(detection_data)

        return detection_data

    def annotate_image(self,
                       image_path: Union[str, Path],
                       detection_data: Dict,
                       save_path: Optional[Union[str, Path]] = None) -> np.ndarray:
        logger.info(f"Anotando imagen: {image_path}")

        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"No se pudo leer la imagen: {image_path}")

            for i, detection in enumerate(detection_data['detections']):
                bbox = detection['bbox']
                class_name = detection['class_name']
                confidence = detection['confidence']

                x1, y1 = int(bbox['x1']), int(bbox['y1'])
                x2, y2 = int(bbox['x2']), int(bbox['y2'])

                color = Config.DETECTION_COLORS[i % len(Config.DETECTION_COLORS)]

                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

                label = f"{class_name}: {confidence:.2f}"

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 1
                (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, thickness)

                cv2.rectangle(image,
                              (x1, y1 - text_height - 10),
                              (x1 + text_width, y1),
                              color, -1)

                cv2.putText(image, label, (x1, y1 - 5), font, font_scale, (255, 255, 255), thickness)

            info_text = f"Detecciones: {detection_data['total_detections']}"
            cv2.putText(image, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if save_path:
                cv2.imwrite(str(save_path), image)
                logger.info(f"Imagen anotada guardada: {save_path}")

            return image

        except Exception as e:
            logger.error(f"Error anotando imagen: {e}")
            raise

    def process_video(self,
                      video_path: Union[str, Path],
                      detection_type: str = "insects",
                      confidence: float = Config.DEFAULT_CONFIDENCE,
                      save_path: Optional[Union[str, Path]] = None) -> Dict:
        logger.info(f"Procesando video: {video_path}")

        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise ValueError(f"No se pudo abrir el video: {video_path}")

            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            logger.info(f"Video: {width}x{height}, {fps} FPS, {total_frames} frames")

            out = None
            if save_path:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(str(save_path), fourcc, fps, (width, height))

            video_stats = {
                'total_frames': total_frames,
                'processed_frames': 0,
                'total_detections': 0,
                'detections_per_frame': [],
                'class_counts_total': {},
                'timestamp': datetime.now().isoformat()
            }

            frame_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                if frame_count % 5 == 0:
                    temp_frame_path = Config.UPLOADS_DIR / f"temp_frame_{frame_count}.jpg"
                    cv2.imwrite(str(temp_frame_path), frame)

                    try:
                        if detection_type == "insects":
                            detection_data = self.detect_insects(temp_frame_path, confidence=confidence)
                        else:
                            detection_data = self.detect_objects(temp_frame_path, confidence=confidence)

                        annotated_frame = self.annotate_image(temp_frame_path, detection_data)

                        video_stats['total_detections'] += detection_data['total_detections']
                        video_stats['detections_per_frame'].append({
                            'frame': frame_count,
                            'detections': detection_data['total_detections'],
                            'classes': detection_data['class_counts']
                        })

                        for class_name, count in detection_data['class_counts'].items():
                            if class_name in video_stats['class_counts_total']:
                                video_stats['class_counts_total'][class_name] += count
                            else:
                                video_stats['class_counts_total'][class_name] = count

                        frame = annotated_frame

                    except Exception as e:
                        logger.warning(f"Error procesando frame {frame_count}: {e}")

                    finally:
                        if temp_frame_path.exists():
                            temp_frame_path.unlink()

                if out is not None:
                    out.write(frame)

                video_stats['processed_frames'] = frame_count

                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    logger.info(f"Progreso: {progress:.1f}% ({frame_count}/{total_frames})")

            cap.release()
            if out is not None:
                out.release()

            logger.info(f"Video procesado: {video_stats['total_detections']} detecciones totales")
            return video_stats

        except Exception as e:
            logger.error(f"Error procesando video: {e}")
            raise

    def export_to_csv(self, detection_data: Dict, save_path: Union[str, Path]) -> str:
        logger.info(f"Exportando a CSV: {save_path}")

        try:
            rows = []

            for detection in detection_data['detections']:
                row = {
                    'timestamp': detection_data['timestamp'],
                    'image_path': detection_data['image_path'],
                    'detection_type': detection_data['detection_type'],
                    'class_id': detection['class_id'],
                    'class_name': detection['class_name'],
                    'confidence': detection['confidence'],
                    'bbox_x1': detection['bbox']['x1'],
                    'bbox_y1': detection['bbox']['y1'],
                    'bbox_x2': detection['bbox']['x2'],
                    'bbox_y2': detection['bbox']['y2'],
                    'bbox_width': detection['bbox']['width'],
                    'bbox_height': detection['bbox']['height'],
                    'bbox_center_x': detection['bbox']['center_x'],
                    'bbox_center_y': detection['bbox']['center_y']
                }
                rows.append(row)

            df = pd.DataFrame(rows)

            df.to_csv(save_path, index=False, encoding=Config.CSV_ENCODING, sep=Config.CSV_SEPARATOR)

            logger.info(f"CSV exportado: {len(rows)} detecciones guardadas")
            return str(save_path)

        except Exception as e:
            logger.error(f"Error exportando CSV: {e}")
            raise

    def export_to_json(self, detection_data: Dict, save_path: Union[str, Path]) -> str:
        logger.info(f"Exportando a JSON: {save_path}")

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(detection_data, f, indent=2, ensure_ascii=False)

            logger.info(f"JSON exportado: {detection_data['total_detections']} detecciones")
            return str(save_path)

        except Exception as e:
            logger.error(f"Error exportando JSON: {e}")
            raise

    def export_to_excel(self, detection_data: Dict, save_path: Union[str, Path]) -> str:
        logger.info(f"Exportando a Excel: {save_path}")

        try:
            with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                rows = []
                for detection in detection_data['detections']:
                    row = {
                        'Timestamp': detection_data['timestamp'],
                        'Imagen': detection_data['image_path'],
                        'Tipo_Detección': detection_data['detection_type'],
                        'ID_Clase': detection['class_id'],
                        'Nombre_Clase': detection['class_name'],
                        'Confianza': detection['confidence'],
                        'X1': detection['bbox']['x1'],
                        'Y1': detection['bbox']['y1'],
                        'X2': detection['bbox']['x2'],
                        'Y2': detection['bbox']['y2'],
                        'Ancho': detection['bbox']['width'],
                        'Alto': detection['bbox']['height'],
                        'Centro_X': detection['bbox']['center_x'],
                        'Centro_Y': detection['bbox']['center_y']
                    }
                    rows.append(row)

                df_detections = pd.DataFrame(rows)
                df_detections.to_excel(writer, sheet_name='Detecciones', index=False)

                summary_rows = []
                for class_name, count in detection_data['class_counts'].items():
                    summary_rows.append({
                        'Clase': class_name,
                        'Cantidad': count,
                        'Porcentaje': (count / detection_data['total_detections']) * 100 if detection_data[
                                                                                                'total_detections'] > 0 else 0
                    })

                df_summary = pd.DataFrame(summary_rows)
                df_summary.to_excel(writer, sheet_name='Resumen_Clases', index=False)

                info_data = {
                    'Parámetro': ['Archivo', 'Timestamp', 'Tipo Detección', 'Total Detecciones', 'Clases Únicas'],
                    'Valor': [
                        detection_data['image_path'],
                        detection_data['timestamp'],
                        detection_data['detection_type'],
                        detection_data['total_detections'],
                        len(detection_data['class_counts'])
                    ]
                }

                df_info = pd.DataFrame(info_data)
                df_info.to_excel(writer, sheet_name='Información', index=False)

            logger.info(f"Excel exportado con 3 hojas")
            return str(save_path)

        except Exception as e:
            logger.error(f"Error exportando Excel: {e}")
            raise

    def get_detection_summary(self, detection_data: Dict) -> str:
        summary = f"""
RESUMEN DE DETECCIÓN
{'=' * 50}
Archivo: {Path(detection_data['image_path']).name}
Timestamp: {detection_data['timestamp']}
Tipo: {detection_data['detection_type'].upper()}
Total detecciones: {detection_data['total_detections']}

DETECCIONES POR CLASE:
"""

        if detection_data['class_counts']:
            for class_name, count in sorted(detection_data['class_counts'].items()):
                percentage = (count / detection_data['total_detections']) * 100 if detection_data[
                                                                                       'total_detections'] > 0 else 0
                summary += f"  • {class_name}: {count} ({percentage:.1f}%)\n"
        else:
            summary += "  • No se encontraron detecciones\n"

        return summary

    def get_model_info_text(self) -> str:
        if not self.model_info:
            return "Información del modelo no disponible"

        info_text = f"""
INFORMACIÓN DEL MODELO
{'=' * 50}
Proyecto: {self.model_info.get('project_name', 'N/A')}
Tipo: {self.model_info.get('model_type', 'N/A')}
Entrenado: {self.model_info.get('training_date', 'N/A')}
Tiempo entrenamiento: {self.model_info.get('training_time_hours', 'N/A')} horas
Épocas: {self.model_info.get('epochs_completed', 'N/A')}

DATASET:
  • Clases: {self.model_info.get('dataset_info', {}).get('total_classes', 'N/A')}
  • Imágenes entrenamiento: {self.model_info.get('dataset_info', {}).get('train_images', 'N/A')}
  • Imágenes validación: {self.model_info.get('dataset_info', {}).get('validation_images', 'N/A')}

MÉTRICAS:
  • mAP50: {self.model_info.get('final_metrics', {}).get('mAP50', 'N/A')}
  • mAP50-95: {self.model_info.get('final_metrics', {}).get('mAP50-95', 'N/A')}
  • Precisión: {self.model_info.get('final_metrics', {}).get('precision', 'N/A')}
  • Recall: {self.model_info.get('final_metrics', {}).get('recall', 'N/A')}

CLASES DE INSECTOS:
"""

        classes = self.model_info.get('classes', [])
        for i, class_name in enumerate(classes, 1):
            info_text += f"  {i:2d}. {class_name}\n"

        return info_text

    def clear_history(self):
        self.detection_history.clear()
        logger.info("Historial de detecciones limpiado")

    def get_history_summary(self) -> str:
        if not self.detection_history:
            return "No hay detecciones en el historial"

        total_detections = sum(data['total_detections'] for data in self.detection_history)
        total_sessions = len(self.detection_history)

        insects_sessions = sum(1 for data in self.detection_history if data['detection_type'] == 'insects')
        objects_sessions = sum(1 for data in self.detection_history if data['detection_type'] == 'objects')

        summary = f"""
HISTORIAL DE DETECCIONES
{'=' * 50}
Total sesiones: {total_sessions}
Total detecciones: {total_detections}
Sesiones insectos: {insects_sessions}
Sesiones objetos: {objects_sessions}
Última detección: {self.detection_history[-1]['timestamp'] if self.detection_history else 'N/A'}
"""

        return summary