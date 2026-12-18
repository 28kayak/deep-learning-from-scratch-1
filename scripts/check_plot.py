import marimo

app = marimo.App()


@app.cell
def _():
    # Environment check only: a cell whose last expression is the axes shows the plot inline.
    import matplotlib.pyplot as plt

    plt.plot([0, 1, 2], [0, 1, 0])
    plt.gca()
    return


if __name__ == "__main__":
    app.run()
