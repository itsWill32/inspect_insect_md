
import gradio as gr
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List
import logging
import traceback
from datetime import datetime

# Imports locales
from src.detector import InsectDetector
from src.utils import FileUtils, ImageUtils, VideoUtils, DataUtils, GradioUtils
from config.config import Config

# Configurar logging
logger = logging.getLogger(__name__)


class GradioInterface:
    """🎨 Interfaz web con Gradio para el detector de insectos"""

    def __init__(self):
        """Inicializar la interfaz"""
        logger.info("🎨 Inicializando interfaz Gradio...")

        # Inicializar detector
        self.detector = InsectDetector()

        # Estado de la aplicación
        self.current_results = None
        self.processing_status = "Listo"

        logger.info("✅ Interfaz Gradio inicializada")

    def process_image(self,
                      image_file: str,
                      detection_type: str,
                      confidence: float,
                      iou_threshold: float,
                      img_size: int) -> Tuple[str, str, str, str, str]:
        """
        🖼️ Procesar imagen y retornar resultados

        """
        try:
            logger.info(f"🖼️ Procesando imagen: {image_file}")

            if image_file is None:
                return None, "❌ Por favor, sube una imagen", "", None, "Error: No hay imagen"

            # Validar archivo
            if not FileUtils.validate_image_file(image_file):
                return None, "❌ Archivo de imagen no válido", "", None, "Error: Imagen inválida"

            # Copiar archivo a uploads
            uploaded_path = FileUtils.copy_file_to_uploads(image_file, "image")

            # Hacer detección según el tipo
            if detection_type == "🐛 Insectos (Modelo Personalizado)":
                detection_data = self.detector.detect_insects(
                    uploaded_path, confidence, iou_threshold, img_size
                )
            else:
                detection_data = self.detector.detect_objects(
                    uploaded_path, confidence, iou_threshold, img_size
                )

            # Guardar resultados actuales
            self.current_results = detection_data

            # Anotar imagen
            output_filename = FileUtils.generate_output_filename(uploaded_path, "detected", ".jpg")
            output_path = Config.OUTPUT_IMAGES_DIR / output_filename

            annotated_image = self.detector.annotate_image(uploaded_path, detection_data, output_path)

            # Generar resumen
            summary = self.detector.get_detection_summary(detection_data)

            # Generar tabla HTML
            table_html = GradioUtils.format_detection_table(detection_data['detections'])

            # Generar gráfico de distribución
            plot_path = None
            if detection_data['class_counts']:
                plot_path = GradioUtils.create_class_distribution_plot(
                    detection_data['class_counts'],
                    f"Distribución de {detection_type}"
                )

            status = f"✅ Procesado: {detection_data['total_detections']} detecciones"

            logger.info(f"✅ Imagen procesada exitosamente: {detection_data['total_detections']} detecciones")

            return str(output_path), summary, table_html, plot_path, status

        except Exception as e:
            error_msg = f"❌ Error procesando imagen: {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            return None, error_msg, "", None, "Error en procesamiento"

    def process_video(self,
                      video_file: str,
                      detection_type: str,
                      confidence: float) -> Tuple[str, str, str]:
        """
        🎬 Procesar video y retornar resultados

        """
        try:
            logger.info(f"🎬 Procesando video: {video_file}")

            if video_file is None:
                return None, "❌ Por favor, sube un video", "Error: No hay video"

            # Validar archivo
            if not FileUtils.validate_video_file(video_file):
                return None, "❌ Archivo de video no válido", "Error: Video inválido"

            # Copiar archivo a uploads
            uploaded_path = FileUtils.copy_file_to_uploads(video_file, "video")

            # Generar ruta de salida
            output_filename = FileUtils.generate_output_filename(uploaded_path, "detected", ".mp4")
            output_path = Config.OUTPUT_VIDEOS_DIR / output_filename

            # Procesar video
            detection_type_clean = "insects" if "Insectos" in detection_type else "objects"

            video_stats = self.detector.process_video(
                uploaded_path,
                detection_type_clean,
                confidence,
                output_path
            )

            # Generar resumen
            summary = f"""
🎬 RESUMEN DEL VIDEO
{'=' * 50}
📁 Archivo: {Path(uploaded_path).name}
📊 Frames procesados: {video_stats['processed_frames']}
🎯 Total detecciones: {video_stats['total_detections']}
📅 Procesado: {video_stats['timestamp']}

📈 DETECCIONES POR CLASE:
"""

            if video_stats['class_counts_total']:
                for class_name, count in sorted(video_stats['class_counts_total'].items()):
                    percentage = (count / video_stats['total_detections']) * 100 if video_stats[
                                                                                        'total_detections'] > 0 else 0
                    summary += f"  • {class_name}: {count} ({percentage:.1f}%)\n"
            else:
                summary += "  • No se encontraron detecciones\n"

            status = f"✅ Video procesado: {video_stats['total_detections']} detecciones en {video_stats['processed_frames']} frames"

            logger.info(f"✅ Video procesado exitosamente")

            return str(output_path), summary, status

        except Exception as e:
            error_msg = f"❌ Error procesando video: {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            return None, error_msg, "Error en procesamiento"

    def export_results(self, export_format: str) -> Tuple[str, str]:
        """
        Exportar resultados en el formato seleccionado

        """
        try:
            if self.current_results is None:
                return None, "❌ No hay resultados para exportar. Procesa una imagen primero."

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            if export_format == "CSV":
                filename = f"detecciones_{timestamp}.csv"
                file_path = Config.EXPORTS_DIR / filename
                self.detector.export_to_csv(self.current_results, file_path)

            elif export_format == "JSON":
                filename = f"detecciones_{timestamp}.json"
                file_path = Config.EXPORTS_DIR / filename
                self.detector.export_to_json(self.current_results, file_path)

            elif export_format == "Excel":
                filename = f"detecciones_{timestamp}.xlsx"
                file_path = Config.EXPORTS_DIR / filename
                self.detector.export_to_excel(self.current_results, file_path)

            elif export_format == "HTML":
                filename = f"reporte_{timestamp}.html"
                file_path = Config.EXPORTS_DIR / filename
                DataUtils.create_detection_report(self.current_results, file_path)

            else:
                return None, f"❌ Formato no soportado: {export_format}"

            success_msg = f"✅ Exportado como {export_format}: {filename}"
            logger.info(success_msg)

            return str(file_path), success_msg

        except Exception as e:
            error_msg = f"❌ Error exportando: {str(e)}"
            logger.error(error_msg)
            return None, error_msg

    def get_model_info(self) -> str:
        """ℹ️ Obtener información del modelo"""
        return self.detector.get_model_info_text()

    def get_history_info(self) -> str:
        """📊 Obtener información del historial"""
        return self.detector.get_history_summary()

    def clear_history(self) -> str:
        """🗑️ Limpiar historial"""
        self.detector.clear_history()
        return "🗑️ Historial limpiado correctamente"

    def create_interface(self) -> gr.Blocks:
        """
        🎨 Crear la interfaz completa de Gradio
        """
        logger.info("🎨 Creando interfaz Gradio...")

        # Tema personalizado
        theme = gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="green",
            neutral_hue="slate"
        )

        with gr.Blocks(
                theme=theme,
                title="🐛 Detector de Insectos - UPChiapas",
                css="""
            .gradio-container {
                max-width: 1200px !important;
                margin: auto !important;
            }
            .header {
                text-align: center;
                background: linear-gradient(45deg, #2c3e50, #3498db);
                color: white;
                padding: 20px;
                border-radius: 10px;
                margin-bottom: 20px;
            }
            .status-box {
                background-color: #f8f9fa;
                border-left: 4px solid #28a745;
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
            }
            """
        ) as interface:

            gr.HTML("""
            <div class="header">
                <h1>🐛 Detector de Insectos con YOLO</h1>
                <h3>Universidad Politécnica de Chiapas</h3>
                <p>Sistema de detección y conteo automático de insectos usando modelos YOLO de Ultralytics</p>
            </div>
            """)


            with gr.Tabs():
                # --------------------------------------------
                # TAB 1: DETECCIÓN EN IMÁGENES
                # --------------------------------------------
                with gr.TabItem("🖼️ Detección en Imágenes"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("### 📁 Subir Imagen")

                            image_input = gr.File(
                                label="Seleccionar imagen",
                                file_types=Config.SUPPORTED_IMAGE_FORMATS,
                                file_count="single"
                            )

                            gr.Markdown("### ⚙️ Configuración")

                            detection_type = gr.Radio(
                                choices=[
                                    "🐛 Insectos (Modelo Personalizado)",
                                    "🎯 Objetos Generales (Preentrenado)"
                                ],
                                value="🐛 Insectos (Modelo Personalizado)",
                                label="Tipo de Detección"
                            )

                            confidence_slider = gr.Slider(
                                minimum=Config.MIN_CONFIDENCE,
                                maximum=Config.MAX_CONFIDENCE,
                                value=Config.DEFAULT_CONFIDENCE,
                                step=0.05,
                                label="Umbral de Confianza"
                            )

                            iou_slider = gr.Slider(
                                minimum=Config.MIN_IOU,
                                maximum=Config.MAX_IOU,
                                value=Config.DEFAULT_IOU,
                                step=0.05,
                                label="Umbral IoU (NMS)"
                            )

                            img_size_dropdown = gr.Dropdown(
                                choices=Config.SUPPORTED_IMG_SIZES,
                                value=Config.DEFAULT_IMG_SIZE,
                                label="Tamaño de Imagen"
                            )

                            process_btn = gr.Button(
                                "🚀 Procesar Imagen",
                                variant="primary",
                                size="lg"
                            )

                        with gr.Column(scale=2):
                            gr.Markdown("### 🎯 Resultados")

                            output_image = gr.Image(
                                label="Imagen con Detecciones",
                                show_label=True
                            )

                            status_text = gr.Textbox(
                                label="Estado del Procesamiento",
                                value="Listo para procesar",
                                interactive=False
                            )

                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 📊 Resumen de Detecciones")
                            summary_text = gr.Textbox(
                                label="Resumen",
                                lines=10,
                                interactive=False
                            )

                        with gr.Column():
                            gr.Markdown("### 📈 Gráfico de Distribución")
                            distribution_plot = gr.Image(
                                label="Distribución de Clases",
                                show_label=True
                            )

                    gr.Markdown("### 📋 Detecciones Detalladas")
                    results_table = gr.HTML(label="Tabla de Resultados")

                    # Conectar función de procesamiento
                    process_btn.click(
                        fn=self.process_image,
                        inputs=[
                            image_input,
                            detection_type,
                            confidence_slider,
                            iou_slider,
                            img_size_dropdown
                        ],
                        outputs=[
                            output_image,
                            summary_text,
                            results_table,
                            distribution_plot,
                            status_text
                        ]
                    )

                # --------------------------------------------
                # TAB 2: DETECCIÓN EN VIDEOS
                # --------------------------------------------
                with gr.TabItem("🎬 Detección en Videos"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("### 📹 Subir Video")

                            video_input = gr.File(
                                label="Seleccionar video",
                                file_types=Config.SUPPORTED_VIDEO_FORMATS,
                                file_count="single"
                            )

                            gr.Markdown("### ⚙️ Configuración")

                            video_detection_type = gr.Radio(
                                choices=[
                                    "🐛 Insectos (Modelo Personalizado)",
                                    "🎯 Objetos Generales (Preentrenado)"
                                ],
                                value="🐛 Insectos (Modelo Personalizado)",
                                label="Tipo de Detección"
                            )

                            video_confidence = gr.Slider(
                                minimum=Config.MIN_CONFIDENCE,
                                maximum=Config.MAX_CONFIDENCE,
                                value=Config.DEFAULT_CONFIDENCE,
                                step=0.05,
                                label="Umbral de Confianza"
                            )

                            process_video_btn = gr.Button(
                                "🚀 Procesar Video",
                                variant="primary",
                                size="lg"
                            )

                            gr.Markdown("""
                            ⚠️ **Nota:** El procesamiento de videos puede tomar varios minutos 
                            dependiendo de la duración y resolución del archivo.
                            """)

                        with gr.Column(scale=2):
                            gr.Markdown("### 🎬 Video Procesado")

                            output_video = gr.Video(
                                label="Video con Detecciones",
                                show_label=True
                            )

                            video_status = gr.Textbox(
                                label="Estado del Procesamiento",
                                value="Listo para procesar video",
                                interactive=False
                            )

                    gr.Markdown("### 📊 Resumen del Video")
                    video_summary = gr.Textbox(
                        label="Estadísticas del Video",
                        lines=15,
                        interactive=False
                    )

                    # Conectar función de procesamiento de video
                    process_video_btn.click(
                        fn=self.process_video,
                        inputs=[
                            video_input,
                            video_detection_type,
                            video_confidence
                        ],
                        outputs=[
                            output_video,
                            video_summary,
                            video_status
                        ]
                    )

                # --------------------------------------------
                # TAB 3: EXPORTACIÓN DE DATOS
                # --------------------------------------------
                with gr.TabItem("📊 Exportar Resultados"):
                    gr.Markdown("""
                    ### 💾 Exportación de Datos

                    Exporta los resultados de las detecciones en diferentes formatos para análisis posterior.

                    **Nota:** Primero debes procesar una imagen en la pestaña "Detección en Imágenes".
                    """)

                    with gr.Row():
                        with gr.Column():
                            export_format = gr.Radio(
                                choices=Config.EXPORT_FORMATS + ["HTML"],
                                value="CSV",
                                label="Formato de Exportación"
                            )

                            export_btn = gr.Button(
                                "📥 Exportar Datos",
                                variant="primary",
                                size="lg"
                            )

                            export_status = gr.Textbox(
                                label="Estado de Exportación",
                                value="Selecciona un formato y haz clic en exportar",
                                interactive=False
                            )

                        with gr.Column():
                            export_file = gr.File(
                                label="Archivo Exportado",
                                interactive=False
                            )

                            gr.Markdown("""
                            ### 📋 Formatos Disponibles:

                            - **CSV**: Datos tabulares para Excel/Python
                            - **JSON**: Datos estructurados para desarrollo
                            - **Excel**: Múltiples hojas con análisis
                            - **HTML**: Reporte visual completo
                            """)

                    # Conectar función de exportación
                    export_btn.click(
                        fn=self.export_results,
                        inputs=[export_format],
                        outputs=[export_file, export_status]
                    )

                # --------------------------------------------
                # TAB 4: INFORMACIÓN DEL MODELO
                # --------------------------------------------
                with gr.TabItem("ℹ️ Información del Modelo"):
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 🤖 Modelo Personalizado")

                            model_info_btn = gr.Button(
                                "📊 Mostrar Info del Modelo",
                                variant="secondary"
                            )

                            model_info_text = gr.Textbox(
                                label="Información del Modelo",
                                lines=20,
                                interactive=False
                            )

                        with gr.Column():
                            gr.Markdown("### 📈 Historial de Detecciones")

                            history_btn = gr.Button(
                                "📊 Ver Historial",
                                variant="secondary"
                            )

                            clear_history_btn = gr.Button(
                                "🗑️ Limpiar Historial",
                                variant="stop"
                            )

                            history_text = gr.Textbox(
                                label="Historial",
                                lines=10,
                                interactive=False
                            )

                            history_status = gr.Textbox(
                                label="Estado",
                                value="Historial listo",
                                interactive=False
                            )

                    gr.Markdown("""
                    ### 🐛 Clases de Insectos Detectadas:

                    1. **Army worm** - Gusano cogollero
                    2. **Legume blister beetle** - Escarabajo ampolla de leguminosas
                    3. **Red spider** - Araña roja
                    4. **Rice gall midge** - Mosquito de la agalla del arroz
                    5. **Rice leaf roller** - Enrollador de hojas del arroz
                    6. **Rice leafhopper** - Saltahojas del arroz
                    7. **Rice water weevil** - Gorgojo acuático del arroz
                    8. **Wheat phloeothrips** - Trips del trigo
                    9. **White backed plant hopper** - Saltahojas de dorso blanco
                    10. **Yellow rice borer** - Barrenador amarillo del arroz
                    """)

                    # Conectar funciones de información
                    model_info_btn.click(
                        fn=self.get_model_info,
                        outputs=[model_info_text]
                    )

                    history_btn.click(
                        fn=self.get_history_info,
                        outputs=[history_text]
                    )

                    clear_history_btn.click(
                        fn=self.clear_history,
                        outputs=[history_status]
                    )

                # --------------------------------------------
                # TAB 5: AYUDA Y DOCUMENTACIÓN
                # --------------------------------------------
                with gr.TabItem("❓ Ayuda"):
                    gr.Markdown("""
                    # 📖 Guía de Uso del Detector de Insectos

                    ## 🚀 Inicio Rápido

                    1. **Subir archivo**: Ve a "Detección en Imágenes" y sube una imagen
                    2. **Seleccionar modelo**: Elige entre insectos (personalizado) u objetos (preentrenado)
                    3. **Ajustar parámetros**: Modifica confianza e IoU según necesites
                    4. **Procesar**: Haz clic en "Procesar Imagen"
                    5. **Exportar**: Ve a "Exportar Resultados" para descargar datos

                    ## ⚙️ Parámetros de Detección

                    ### 🎯 Umbral de Confianza
                    - **Bajo (0.1-0.3)**: Detecta más objetos, pero con mayor posibilidad de falsos positivos
                    - **Medio (0.25-0.5)**: Balance entre precisión y detección
                    - **Alto (0.5-0.9)**: Solo detecciones muy confiables, menor cantidad

                    ### 🔄 Umbral IoU (NMS)
                    - Controla la supresión de detecciones duplicadas
                    - **Bajo (0.1-0.3)**: Elimina más detecciones superpuestas
                    - **Alto (0.5-0.8)**: Permite más detecciones superpuestas

                    ### 📏 Tamaño de Imagen
                    - **320-416**: Más rápido, menor precisión
                    - **640**: Balance óptimo (recomendado)
                    - **832-1024**: Más lento, mayor precisión

                    ## 📊 Interpretación de Resultados

                    ### 🎯 Bounding Boxes
                    - **Verde**: Alta confianza (>0.7)
                    - **Amarillo**: Confianza media (0.4-0.7)
                    - **Rojo**: Baja confianza (<0.4)

                    ### 📈 Métricas del Modelo
                    - **mAP50**: Precisión media a IoU=0.5
                    - **mAP50-95**: Precisión media promediada sobre IoUs 0.5-0.95
                    - **Precisión**: Proporción de detecciones correctas
                    - **Recall**: Proporción de objetos reales detectados

                    ## 📁 Formatos Soportados

                    ### 🖼️ Imágenes
                    - JPG, JPEG, PNG, BMP, TIFF, WebP
                    - Tamaño máximo: 50 MB

                    ### 🎬 Videos
                    - MP4, AVI, MOV, MKV, WebM
                    - Duración máxima: 5 minutos
                    - Tamaño máximo: 50 MB

                    ## 🐛 Solución de Problemas

                    ### ❌ Error: "Modelo no encontrado"
                    - Verifica que `trained_insect_detector.pt` esté en la carpeta `models/`

                    ### ⚠️ Pocas detecciones
                    - Reduce el umbral de confianza
                    - Usa una imagen con mejor iluminación
                    - Verifica que los insectos sean del tipo entrenado

                    ### 🐌 Procesamiento lento
                    - Reduce el tamaño de imagen
                    - Usa archivos más pequeños
                    - Cierra otros programas pesados

                    ## 📞 Soporte

                    **Universidad Politécnica de Chiapas**  
                    Actividad Final 2: Detección y Conteo de Insectos con YOLO

                    Para problemas técnicos, revisa los logs en la consola o contacta al instructor.
                    """)

            # ============================================
            # FOOTER
            # ============================================
            gr.HTML("""
            <div style="text-align: center; margin-top: 30px; padding: 20px; 
                        background-color: #f8f9fa; border-radius: 10px;">
                <p><strong>🐛 Detector de Insectos con YOLO - Universidad Politécnica de Chiapas</strong></p>
                <p>Desarrollado usando Ultralytics YOLO y Gradio</p>
                <p><em>Actividad Final 2: Detección y Conteo de Insectos</em></p>
            </div>
            """)

        logger.info("✅ Interfaz Gradio creada exitosamente")
        return interface

    def launch(self, share: bool = False, debug: bool = True):
        """
        🚀 Lanzar la aplicación Gradio

        Args:
            share: Crear enlace público
            debug: Modo debug
        """
        try:
            logger.info("🚀 Lanzando aplicación Gradio...")

            # Crear interfaz
            interface = self.create_interface()

            # Configurar y lanzar
            interface.launch(
                server_name=Config.SERVER_HOST,
                server_port=Config.SERVER_PORT,
                share=share or Config.SHARE_GRADIO,
                debug=debug or Config.DEBUG_MODE,
                show_error=True,
                quiet=False,
                inbrowser=True,  # Abrir automáticamente en navegador
                prevent_thread_lock=False
            )

        except Exception as e:
            logger.error(f"❌ Error lanzando aplicación: {e}")
            raise


def create_gradio_app() -> GradioInterface:

    return GradioInterface()