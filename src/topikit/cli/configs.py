"""`topikit-configs`: write the YAML files that mirror the schemas.

Usage:

    topikit-configs            # rewrite stale files in configs/

    topikit-configs --check    # fail instead, listing stale files
"""

import click
import rootutils

from nuikit import configgen, registry
from nuikit.errors import ConfigError, cli_boundary

from topikit import paths
from topikit.config import GENERATED

# Loads .env and sets PROJECT_ROOT, as every entry point does (ENV-2).
rootutils.setup_root(__file__, indicator=".project-root")


@click.command(help=__doc__)
@click.option("--check", is_flag=True, help="Fail if any file is stale.")
@cli_boundary
def main(*, check: bool) -> None:
    files = [*GENERATED, *registry.config_files("topikit")]
    if check:
        if stale := configgen.stale(files, paths.CONFIGS_DIR):
            names = ", ".join(str(p.relative_to(paths.ROOT)) for p in stale)
            raise ConfigError(f"stale configs: {names}; run `make configs`")
        return
    for path in configgen.write(files, paths.CONFIGS_DIR):
        click.echo(f"wrote {path.relative_to(paths.ROOT)}")
