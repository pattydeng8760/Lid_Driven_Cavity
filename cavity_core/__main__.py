import argparse
import tomllib
from . import LidDrivenCavity


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('case', nargs='?', default='cavity.toml')
    with open(parser.parse_args(args).case, 'rb') as stream:
        return LidDrivenCavity(tomllib.load(stream)).main()


if __name__ == '__main__':
    main()
