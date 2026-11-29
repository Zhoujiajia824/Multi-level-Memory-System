"""Small SDK-side numeric helpers compatible with official Python 3.7.

No global stdlib patching or geometry simplification: this is the ordinary
Euclidean distance formula for finite public coordinates of equal dimensions.
"""
import math


def distance(first, second):
    a, b = tuple(first), tuple(second)
    if len(a) != len(b):
        raise ValueError("distance coordinates must have matching dimensions")
    return math.sqrt(math.fsum((float(x)-float(y))**2 for x,y in zip(a,b)))
