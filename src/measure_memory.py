"""Память Llama до и после замены Linear на QuantizedLinear.

Запуск из корня репозитория (CUDA, torch, triton, transformers, accelerate):
  python3 src/measure_memory.py --quantize-lm-head

По умолчанию lm_head пропускается, как в load_quantized_llama.
Объём модели включает параметры и буферы (в том числе packed-веса и scale).
Общие Parameter/Buffer-объекты, например tied embedding/lm_head, считаются
один раз функцией bytes_of_params. Разные views одного storage эта функция
не объединяет. CUDA-показатели относятся ко всему текущему процессу на GPU.
Прямой проход не выполняется: активации и KV-кэш не измеряются.
"""

from __future__ import annotations

import argparse
import gc

from llama_shapes import MODEL_ID


def format_bytes(value: int) -> str:
    return f"{value:,} Б ({value / 1e9:.4f} GB; {value / 2**30:.4f} GiB)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID, help="Имя или локальный путь модели")
    parser.add_argument("--device", default="cuda:0", help="CUDA-устройство, например cuda:0")
    parser.add_argument("--pack-bits", type=int, choices=(8, 32), default=8)
    parser.add_argument("--per-tensor", action="store_true", help="Один scale на тензор вместо per-row")
    parser.add_argument("--quantize-lm-head", action="store_true", help="Также квантизовать lm_head")
    args = parser.parse_args()

    # --help работает и без установленных GPU-зависимостей.
    try:
        import torch
        from transformers import AutoModelForCausalLM

        from linear import replace_linear_with_quantized
        from quantize_llama import bytes_of_params, count_linears
    except ImportError as exc:
        parser.error(f"Не установлена зависимость: {exc}. Нужны torch, triton, transformers и accelerate.")

    if not torch.cuda.is_available():
        parser.error("Для квантизации необходима доступная CUDA GPU")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("--device должен указывать CUDA-устройство")
    torch.cuda.set_device(device)

    def snapshot() -> dict[str, int]:
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        return {
            "model_bytes": bytes_of_params(model),
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
        }

    print(f"Модель: {args.model}")
    print(f"GPU: {torch.cuda.get_device_name(device)}; исходные веса: bf16")
    print(f"Упаковка: int{args.pack_bits}; scale: {'per-tensor' if args.per_tensor else 'per-row'}")
    print(f"Квантизация lm_head: {'да' if args.quantize_lm_head else 'нет'}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=str(device)
    )
    model.eval()
    before = snapshot()
    linears_before, _ = count_linears(model)

    # Заменяем слои той же модели; вторую копию модели не загружаем.
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        replaced = replace_linear_with_quantized(
            model,
            pack_bits=args.pack_bits,
            per_row=not args.per_tensor,
            skip_names=set() if args.quantize_lm_head else {"lm_head"},
        )
    after = snapshot()
    peak = torch.cuda.max_memory_allocated(device)
    linears_after, quantized_after = count_linears(model)

    for key, label in (
        ("model_bytes", "Параметры и буферы модели"),
        ("allocated_bytes", "CUDA allocated — занято тензорами процесса"),
        ("reserved_bytes", "CUDA reserved — зарезервировано PyTorch"),
    ):
        print(f"\n{label}:")
        print(f"  До:    {format_bytes(before[key])}")
        print(f"  После: {format_bytes(after[key])}")

    original = before["model_bytes"]
    quantized = after["model_bytes"]
    print(f"\nЭкономия объёма модели: {format_bytes(original - quantized)}")
    if original:
        print(f"Сокращение объёма: {(1 - quantized / original) * 100:.2f}%")
    if quantized:
        print(f"Коэффициент сжатия: {original / quantized:.3f}x")
    print(f"Linear до: {linears_before}; заменено: {replaced}")
    print(f"После: nn.Linear={linears_after}, QuantizedLinear={quantized_after}")
    print(f"Пик CUDA allocated во время квантизации: {format_bytes(peak)}")
    print("\nCUDA-снимки сделаны после освобождения неиспользуемого кэша PyTorch.")
    print("CUDA allocated/reserved не включают всю память драйвера и CUDA-библиотек.")
    print("Активации и KV-кэш не измерялись: forward не выполнялся.")


if __name__ == "__main__":
    main()
