from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

import config


def _mask_key(key: str) -> str:
    if len(key) <= 10:
        return "*" * len(key)
    return f"{key[:4]}****...{key[-4:]}"


def _validate_key(raw_key: str) -> str | None:
    key = (raw_key or "").strip()
    if not key or key == "PASTE_YOUR_GROQ_API_KEY_HERE":
        return "Введён пустой ключ или шаблонная строка."
    if "\x16" in key or any(ord(c) < 32 or ord(c) == 127 for c in key):
        return (
            "Ключ содержит управляющие символы (в Windows PowerShell getpass воспринимает "
            "Ctrl+V как символ ^V). Вставляйте правой кнопкой мыши / Shift+Insert или "
            "используйте: python setup_secrets.py --from-env <путь_к_.env>"
        )
    if any(c.isspace() for c in key) or not all(33 <= ord(c) <= 126 for c in key):
        return "Ключ содержит пробелы или недопустимые не-ASCII символы."
    if len(key) < 20:
        return f"Ключ слишком короткий ({len(key)} символов). Проверьте корректность GROQ_API_KEY."
    return None


def _save_and_verify(key: str) -> int:
    try:
        keyring.set_password(config.KEYRING_SERVICE_NAME, config.KEYRING_GROQ_KEY_NAME, key)
        verified = keyring.get_password(config.KEYRING_SERVICE_NAME, config.KEYRING_GROQ_KEY_NAME)
    except KeyringError as exc:
        print(f"[ОШИБКА] Не удалось записать ключ в keyring: {exc}")
        return 1

    if verified != key:
        print("[ОШИБКА] Проверка чтения после записи не пройдена.")
        return 1

    print(f"[OK] Ключ сохранён и проверен: {_mask_key(verified)}")
    print("После проверки запуска Джарвиса вы можете безопасно удалить старые .env и secrets.json.")
    return 0


def _check_secret() -> int:
    try:
        stored = keyring.get_password(config.KEYRING_SERVICE_NAME, config.KEYRING_GROQ_KEY_NAME)
    except KeyringError as exc:
        print(f"[ОШИБКА] Не удалось обратиться к системному хранилищу keyring: {exc}")
        return 1

    if not stored or not stored.strip():
        print(
            f"[НЕ НАЙДЕН] Ключ '{config.KEYRING_GROQ_KEY_NAME}' отсутствует в сервисе "
            f"'{config.KEYRING_SERVICE_NAME}'."
        )
        print("Запустите без флагов: python setup_secrets.py")
        return 1

    clean = stored.strip()
    err = _validate_key(clean)
    if err is not None:
        print(
            f"[НЕВАЛИДНЫЙ КЛЮЧ] В сервисе '{config.KEYRING_SERVICE_NAME}' сохранён повреждённый ключ "
            f"(len={len(clean)}): {err}"
        )
        return 1

    print(
        f"[OK] Ключ найден в Windows Credential Manager "
        f"(сервис='{config.KEYRING_SERVICE_NAME}', ключ='{config.KEYRING_GROQ_KEY_NAME}', "
        f"значение={_mask_key(clean)})."
    )
    return 0


def _delete_secret() -> int:
    try:
        keyring.delete_password(config.KEYRING_SERVICE_NAME, config.KEYRING_GROQ_KEY_NAME)
        print(
            f"[УДАЛЕНО] Ключ '{config.KEYRING_GROQ_KEY_NAME}' удалён из сервиса "
            f"'{config.KEYRING_SERVICE_NAME}'."
        )
        return 0
    except PasswordDeleteError:
        print(
            f"[ИНФО] Ключ '{config.KEYRING_GROQ_KEY_NAME}' в сервисе "
            f"'{config.KEYRING_SERVICE_NAME}' не обнаружен."
        )
        return 0
    except KeyringError as exc:
        print(f"[ОШИБКА] Не удалось удалить ключ из keyring: {exc}")
        return 1


def _set_secret_from_env(env_path_str: str) -> int:
    env_path = Path(env_path_str).expanduser().resolve()
    if not env_path.is_file():
        print(f"[ОШИБКА] Файл не найден: {env_path}")
        return 1

    extracted_key = ""
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == "GROQ_API_KEY":
                extracted_key = value.strip().strip("\"'")
                break
    except OSError as exc:
        print(f"[ОШИБКА] Не удалось прочитать файл '{env_path}': {exc}")
        return 1

    err = _validate_key(extracted_key)
    if err is not None:
        print(f"[ОШИБКА] Некорректный GROQ_API_KEY в '{env_path}': {err}")
        return 1

    return _save_and_verify(extracted_key)


def _set_secret_interactive() -> int:
    if sys.stdin is None:
        print("[ОШИБКА] Интерактивный ввод недоступен. Запустите скрипт из терминала PowerShell (python.exe).")
        return 1

    print(
        f"Сохранение GROQ API ключа в Диспетчер учётных данных Windows "
        f"(сервис='{config.KEYRING_SERVICE_NAME}', имя='{config.KEYRING_GROQ_KEY_NAME}')."
    )
    print("Подсказка для PowerShell: для вставки используйте правый клик мыши или Shift+Insert (не Ctrl+V).")
    try:
        raw_key = getpass.getpass("Введите GROQ_API_KEY (ввод скрыт): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nОперация отменена пользователем.")
        return 1

    err = _validate_key(raw_key)
    if err is not None:
        print(f"[ОШИБКА] {err}")
        return 1

    return _save_and_verify(raw_key)


def main() -> int:
    try:
        if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(
        description="Управление API-ключом Джарвиса в Диспетчере учётных данных Windows (keyring)."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Проверить наличие и корректность ключа в keyring.")
    group.add_argument("--delete", action="store_true", help="Удалить ключ из keyring.")
    group.add_argument("--from-env", metavar="PATH", help="Импортировать GROQ_API_KEY из указанного .env файла.")
    args = parser.parse_args()

    if args.check:
        return _check_secret()
    if args.delete:
        return _delete_secret()
    if args.from_env:
        return _set_secret_from_env(args.from_env)
    return _set_secret_interactive()


if __name__ == "__main__":
    raise SystemExit(main())
