#!/usr/bin/env python3
"""Linear regression from scratch (OLS + gradient descent)."""
import sys, math, random

def ols(x, y):
    n = len(x); mx = sum(x)/n; my = sum(y)/n
    num = sum((xi-mx)*(yi-my) for xi,yi in zip(x,y))
    den = sum((xi-mx)**2 for xi in x)
    slope = num/den if den else 0
    intercept = my - slope*mx
    y_pred = [slope*xi+intercept for xi in x]
    ss_res = sum((yi-yp)**2 for yi,yp in zip(y,y_pred))
    ss_tot = sum((yi-my)**2 for yi in y)
    r2 = 1 - ss_res/ss_tot if ss_tot else 0
    return slope, intercept, r2

def gradient_descent(x, y, lr=0.01, epochs=1000):
    m, b = 0.0, 0.0; n = len(x)
    for _ in range(epochs):
        dm = -2/n * sum(xi*(yi-m*xi-b) for xi,yi in zip(x,y))
        db = -2/n * sum(yi-m*xi-b for xi,yi in zip(x,y))
        m -= lr*dm; b -= lr*db
    return m, b

def plot_ascii(x, y, slope, intercept, w=60, h=20):
    mn_x, mx_x = min(x), max(x); mn_y, mx_y = min(y), max(y)
    grid = [[' ']*w for _ in range(h)]
    for xi, yi in zip(x, y):
        col = int((xi-mn_x)/(mx_x-mn_x)*(w-1)) if mx_x!=mn_x else 0
        row = h-1-int((yi-mn_y)/(mx_y-mn_y)*(h-1)) if mx_y!=mn_y else 0
        grid[max(0,min(h-1,row))][max(0,min(w-1,col))] = '●'
    for xi in range(w):
        xv = mn_x + xi/(w-1)*(mx_x-mn_x)
        yv = slope*xv + intercept
        row = h-1-int((yv-mn_y)/(mx_y-mn_y)*(h-1)) if mx_y!=mn_y else 0
        if 0 <= row < h: grid[row][xi] = '─' if grid[row][xi]==' ' else grid[row][xi]
    for row in grid: print('│' + ''.join(row))
    print('└' + '─'*w)

if __name__ == '__main__':
    if '--demo' in sys.argv:
        random.seed(42)
        x = [i*0.5 for i in range(20)]
        y = [2*xi + 3 + random.gauss(0, 1) for xi in x]
        slope, intercept, r2 = ols(x, y)
        print(f"OLS: y = {slope:.3f}x + {intercept:.3f} (R²={r2:.4f})\n")
        plot_ascii(x, y, slope, intercept)
    else:
        print("Usage: linreg.py --demo")
