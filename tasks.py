import numpy as np
import matplotlib.pyplot as plt

"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    species = ("setosa", "versicolor", "virginica")
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    ax.contourf(xx,yy, region, alpha=0.5, levels=(-0.5,0.5,1.5,2.5))
    for class_id,name in enumerate(species):
        observed = X[y==class_id]
        ax.scatter(observed[:,0],observed[:,1],label=name)
    ax.set_xlabel('Petal length (cm)')
    ax.set_ylabel('Petal width (cm)')
    ax.set_title('Predicted regions and observed flowers')
    ax.legend(title = "Observed species")
    #raise NotImplementedError("TODO A: 2D decision regions")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    levels = np.linspace(0,1,11)
    for i, (ax, class_name) in enumerate(zip(axes, class_names)):
        image = ax.contourf(xx, yy, probabilities[:,:,i], alpha=0.5, levels=levels)
        ax.set_title(f'Class {class_name} probability')
        ax.set_xlabel('Petal length (cm)')
        ax.set_ylabel('Petal width (cm)')
        ax.figure.colorbar(image, ax=ax,ticks=np.linspace(0,1,6) ,label='Probability')

    #raise NotImplementedError("TODO B: class probability maps")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    species = ("setosa", "versicolor", "virginica")
    # TODO C: observed points + linear binary 0.5 boundary plane.
    w2,w3,w4 = model.coef_[0]
    bias = model.intercept_[0]
    x2 = np.linspace(X[:,0].min(), X[:,0].max(), 45)
    x3 = np.linspace(X[:,1].min(), X[:,1].max(), 45)
    x2_grid, x3_grid = np.meshgrid(x2, x3)
    x4_grid = (-w2*x2_grid - w3*x3_grid - bias) / w4
    x4_min, x4_max = X[:,2].min(), X[:,2].max()
    within_range = (x4_grid >= x4_min) & (x4_grid <= x4_max)
    x4_grid = np.where(within_range, x4_grid, np.nan)
    ax.plot_surface(x2_grid, x3_grid, x4_grid, alpha=0.3, linewidth=0)
    for class_id in model.classes_:
        observed = X[y==class_id]
        ax.scatter(observed[:,0],observed[:,1],observed[:,2],label=species[class_id])
    ax.set(xlabel="Sepal width (cm)", ylabel="Petal length (cm)", zlabel="Petal width (cm)",title="Decision plane")
    ax.legend(loc = "upper left")
    ax.figure.set_layout_engine("constrained")
    # The supplied binary model is fitted in raw feature units.
    #raise NotImplementedError("TODO C: 3D decision boundary")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    species = ("setosa", "versicolor", "virginica")
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 11)
    x2_grid, x3_grid, x4_grid = np.meshgrid(x2, x3, x4)
    probes = np.column_stack((x2_grid.ravel(), x3_grid.ravel(), x4_grid.ravel()))
    virginica_column = list(model.classes_).index(2)
    p_virginica = model.predict_proba(probes)[:, virginica_column]
    image = ax.scatter(x2_grid.ravel(), x3_grid.ravel(), x4_grid.ravel(), c=p_virginica, cmap='viridis', vmin=0, vmax=1)
    for class_id in model.classes_:
        observed = X[y==class_id]
        ax.scatter(observed[:,0],observed[:,1],observed[:,2],label=species[class_id])
    ax.set(xlabel="Sepal width (cm)", ylabel="Petal length (cm)", zlabel="Petal width (cm)",title="3D probability view")
    ax.figure.colorbar(image, ax=ax, label='Probability of Virginica', ticks=np.linspace(0,1,6))
    # Supplement the volume with slices if helpful. Label all three features.
    #raise NotImplementedError("TODO D: 3D probability view")

# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    weights, bias = state
    xx, yy, scaled_probes = grid

    scores = scaled_probes @ weights + bias
    region = scores.argmax(axis=1).reshape(shape)

    plot_regions(ax, xx, yy, region, X, y)
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
# Optional Task 4 extension: use a saved (W,b) pair, without retraining.
#raise NotImplementedError("Optional TODO: learning animation")