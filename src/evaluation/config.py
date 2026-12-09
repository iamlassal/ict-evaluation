"""Small TOML-to-CLI bridge: argparse remains the source of option validation."""

import argparse
from pathlib import Path
import sys
import tomllib

from evaluation.splits import split_settings


def add_config_arguments(cli):
    cli.add_argument("--config", type=Path, help="TOML options; explicit CLI values take precedence")
    cli.add_argument("--split-mode", choices=("predefined", "generated"), default="predefined")
    cli.add_argument("--split-ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15],
                     metavar=("TRAIN", "VAL", "TEST"), help="nonnegative ratios summing to 1; generated mode only")
    cli.add_argument("--split-seed", type=int, default=42, help="fixed split seed, independent of model/training seed")


def parse_config_args(cli, argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--config", type=Path)
    path = probe.parse_known_args(argv)[0].config
    source, tokens = None, []
    if path is not None:
        try:
            source = path.read_text()
            options = tomllib.loads(source)
            actions = {a.dest: a for a in cli._actions if a.dest not in ("help", "config")}
            unknown = options.keys() - actions.keys()
            if unknown:
                raise ValueError(f"Unknown TOML options: {sorted(unknown)}")
            for key, value in options.items():
                action = actions[key]
                flag = action.option_strings[0]
                if isinstance(action, argparse._StoreTrueAction):
                    if type(value) is not bool:
                        raise ValueError(f"{key} must be true or false")
                    if value:
                        tokens.append(flag)
                elif action.nargs == 3:
                    if not isinstance(value, list) or len(value) != 3 or any(type(v) not in (int, float) for v in value):
                        raise ValueError(f"{key} must contain three numbers")
                    tokens.extend([flag, *(str(v) for v in value)])
                else:
                    if type(value) not in (str, int, float):
                        raise ValueError(f"{key} must be a scalar CLI value")
                    tokens.append(f"{flag}={value}")
        except (OSError, ValueError) as exc:
            cli.error(str(exc))
    args = cli.parse_args(tokens + argv)
    try:
        split_settings(vars(args))
    except ValueError as exc:
        cli.error(str(exc))
    # Strings keep the existing JSON run configuration serializable.
    args.config = str(path.resolve()) if path else None
    args.configuration_toml = source
    return args
