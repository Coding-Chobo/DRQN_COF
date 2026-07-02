# tools/check_env_config.py

from __future__ import annotations

import ast
import importlib
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def collect_config_attrs_from_env(env_file: Path) -> set[str]:
    source = env_file.read_text(encoding="utf-8")
    tree = ast.parse(source)
    attrs: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "c":
                attrs.add(node.attr)
            elif isinstance(node.value, ast.Attribute):
                # self.cfg.xxx 형태도 같이 검사한다.
                if isinstance(node.value.value, ast.Name) and node.value.value.id == "self" and node.value.attr == "cfg":
                    attrs.add(node.attr)

    return attrs


def collect_boss_config_fields() -> set[str]:
    module = importlib.import_module("configs.boss_config")
    BossConfig = getattr(module, "BossConfig")

    if is_dataclass(BossConfig):
        return {f.name for f in fields(BossConfig)}

    cfg = BossConfig()
    return {name for name in dir(cfg) if not name.startswith("_")}


def main() -> None:
    env_file = PROJECT_ROOT / "envs" / "cof_boss_env.py"
    used_attrs = collect_config_attrs_from_env(env_file)
    config_fields = collect_boss_config_fields()

    missing = sorted(used_attrs - config_fields)
    unused = sorted(config_fields - used_attrs)

    print("=" * 80)
    print("CoF Boss DRQN config/env 검사")
    print("=" * 80)

    if missing:
        print("\n[문제] env에서 사용하지만 BossConfig에 없는 값")
        for name in missing:
            print(f"  - {name}")
    else:
        print("\n[정상] env에서 사용하는 모든 config 값이 BossConfig에 존재함")

    if unused:
        print("\n[참고] BossConfig에는 있지만 env에서 직접 사용되지 않는 값")
        for name in unused:
            print(f"  - {name}")

    print("\n검사 완료")
    print("=" * 80)

    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
