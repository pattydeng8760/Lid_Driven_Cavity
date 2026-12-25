from cavity_core import LidDrivenCavity
from cavity_core.__main__ import main


def run(case):
    return LidDrivenCavity(case).main()


if __name__ == '__main__':
    main()
