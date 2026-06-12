"""Gradio UI for GPT Image 2 image editing via EvoLink API."""

from __future__ import annotations

import os

import gradio as gr
from dotenv import load_dotenv
from PIL import Image

from evolink_client import EvoLinkError, edit_image

load_dotenv()

SIZE_OPTIONS = ["auto", "1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9"]
RESOLUTION_OPTIONS = ["1K", "2K", "4K"]
QUALITY_OPTIONS = ["low", "medium", "high"]


def run_edit(
    api_key: str,
    input_image,
    prompt: str,
    mask_image,
    size: str,
    resolution: str,
    quality: str,
    progress=gr.Progress(),
):
    key = (api_key or os.getenv("EVOLINK_API_KEY", "")).strip()
    if not key:
        raise gr.Error("请填写 EvoLink API Key，或在 .env 中设置 EVOLINK_API_KEY")

    if input_image is None:
        raise gr.Error("请上传要编辑的图像")

    if not prompt or not prompt.strip():
        raise gr.Error("请输入编辑描述（prompt）")

    image = Image.fromarray(input_image).convert("RGB")
    mask = None
    if mask_image is not None:
        mask = Image.fromarray(mask_image).convert("RGBA")

    status_text = {"value": "准备中..."}

    def on_progress(status: str, pct: int) -> None:
        status_text["value"] = f"{status} ({pct}%)"
        progress(pct / 100, desc=status_text["value"])

    try:
        result = edit_image(
            key,
            image,
            prompt.strip(),
            mask=mask,
            size=size,
            resolution=resolution,
            quality=quality,
            on_progress=on_progress,
        )
    except EvoLinkError as exc:
        raise gr.Error(str(exc)) from exc

    return result


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="GPT Image 2 图像编辑") as demo:
        gr.Markdown(
            """
            # GPT Image 2 图像编辑

            上传图像并输入编辑描述，调用 [EvoLink GPT Image 2 API](https://docs.evolink.ai/en/api-manual/image-series/gpt-image-2/gpt-image-2-image-generation) 生成编辑后的图像。

            - 支持图生图 / 图像编辑
            - 可选上传蒙版（PNG 透明区域为待编辑区域）进行局部重绘
            - 尺寸选 **auto** 时，自动匹配输入图像的宽高比（配合分辨率档位计费，比 API 原生 auto 更省）
            - 生成结果为异步任务，请耐心等待
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                api_key = gr.Textbox(
                    label="API Key",
                    placeholder="sk-... 或留空使用环境变量 EVOLINK_API_KEY",
                    type="password",
                )
                input_image = gr.Image(label="输入图像", type="numpy")
                prompt = gr.Textbox(
                    label="编辑描述 (Prompt)",
                    placeholder="例如：在她旁边加一只可爱的猫",
                    lines=3,
                )
                mask_image = gr.Image(
                    label="蒙版（可选，局部重绘）",
                    type="numpy",
                    image_mode="RGBA",
                )
                with gr.Accordion("高级参数", open=False):
                    size = gr.Dropdown(
                        SIZE_OPTIONS,
                        value="auto",
                        label="尺寸比例",
                        info="auto：按输入图宽高比自动匹配最近支持比例",
                    )
                    resolution = gr.Dropdown(RESOLUTION_OPTIONS, value="1K", label="分辨率")
                    quality = gr.Dropdown(QUALITY_OPTIONS, value="medium", label="质量")

                submit_btn = gr.Button("开始编辑", variant="primary")

            with gr.Column(scale=1):
                output_image = gr.Image(label="生成结果", type="pil")
                gr.Markdown(
                    "提示：生成图像链接有效期约 24 小时，请及时保存本地结果。"
                )

        submit_btn.click(
            fn=run_edit,
            inputs=[api_key, input_image, prompt, mask_image, size, resolution, quality],
            outputs=output_image,
        )

        # gr.Examples(
        #     examples=[
        #         [
        #             None,
        #             "将背景替换为星空夜景，保持人物不变",
        #             None,
        #             "auto",
        #             "1K",
        #             "medium",
        #         ],
        #         [
        #             None,
        #             "Add a cute cat next to her",
        #             None,
        #             "1:1",
        #             "1K",
        #             "medium",
        #         ],
        #     ],
        #     inputs=[api_key, input_image, prompt, mask_image, size, resolution, quality],
        #     label="示例 Prompt",
        # )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860)
