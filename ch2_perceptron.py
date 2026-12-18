import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    print("hello world")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #2.3 パーセプトロンの実装
    """)


@app.function
# 0 : x1*w1 + x2*w2  <= theta
# 1 : x1*w1 + x2*w2  >  theta
def AND(x1, x2):
    w1,w2, theta = 0.5, 0.5, 0.7
    tmp = x1*w1 + x2*w2 
    if tmp <= theta: 
        return 0
    elif tmp > theta:
        return 1


@app.cell
def _():
    print(AND(0,0))
    print(AND(0,1))
    print(AND(1,0))
    print(AND(1,1))


@app.cell
def _():
    # Same structure as AND, only the parameters change
    def NAND(x1, x2):
        w1, w2, theta = -0.5, -0.5, -0.7
        tmp = x1*w1 + x2*w2
        if tmp <= theta:
            return 0
        elif tmp > theta:
            return 1


    def OR(x1, x2):
        w1, w2, theta = 0.5, 0.5, 0.2
        tmp = x1*w1 + x2*w2
        if tmp <= theta:
            return 0
        elif tmp > theta:
            return 1

    return NAND, OR


@app.cell(hide_code=True)
def _(NAND, OR):
    for _x1, _x2 in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        print(f"({_x1}, {_x2}) -> AND={AND(_x1, _x2)}  NAND={NAND(_x1, _x2)}  OR={OR(_x1, _x2)}")


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2.3.2 重みとバイアスの導入
    """)


@app.cell
def _():
    import numpy as np
    x=np.array([0, 1])
    w=np.array([0.5, 0.5])
    b=-0.7
    print(w*x)
    print(np.sum(w*x))
    print(b + np.sum(w*x))


    return


if __name__ == "__main__":
    app.run()
