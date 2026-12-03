This is SPATA
=============

A method to analyze the statistical patterns of tabular datasets and the decision boundaries of machine learning models.

-----

If you use SPATA, please cite the primary conference paper: `https://doi.org/10.1007/978-3-032-19102-1_22 <https://doi.org/10.1007/978-3-032-19102-1_22>`_

Check out the official documentation: `https://spata.readthedocs.io/en/latest <https://spata.readthedocs.io/en/latest/>`_

Explore the open source code repository: `https://github.com/vitorinojoao/spata <https://github.com/vitorinojoao/spata>`_

Install it from the Python Package Index: `https://pypi.org/project/spata <https://pypi.org/project/spata/>`_

-----

How it works
------------

A **SPATA Card** provides a domain-independent representation of any tabular dataset or ML model, in a systematic and deterministic manner.

Each feature (column) is mapped into a set of hierarchical **projections**, and all the data instances (rows) are summarized as **regions** of a discrete space.

It can be saved in the following JSON structure:

.. code:: python

    {
        "type": "spata",
        "subtype": "card",
        "hexdigest": hash of base Card object,
        "subhexdigest": hash of base Card object,
        "version": str of package version,
        "timestamp": int of creation timestamp,
        "info": {
            "name": str,
            "granularity": int,
            "dtype_optimized": numpy.dtype for "int8" or "int16" or "int32",
            "dtype_safe": numpy.dtype for "int8" or "int16" or "int32" or "int64",
            "n_features": int,
            "n_projections": int,
            "n_regions": int,
            "n_instances": int,
        },
        "features": {
            f1: {
                "name": str,
                "init": "inferred" or "configured",
                "type": "continuous" or "discrete" or "categorical",
                "dtype": numpy.dtype for any numeric scalar type,
                "n_projections": int,
                "projection_min": p1,
                "projection_max": p2,
            },
            f2: { ... },
            ...
        },
        "projections": {
            f1: {
                p1: {
                    "bin_min": float,
                    "bin_max": float,
                    "n_regions": int,
                    "n_instances": int,
                },
                p2: { ... },
                ...
            },
            f2: {
                p1: { ... },
                p2: { ... },
                ...
            },
            ...
        },
        "regions": {
            (p1, p1, ...): {
                "n_instances": int,
            },
            (p1, p2, ...): { ... },
            (p2, p1, ...): { ... },
            (p2, p2, ...): { ... },
            ...
        }
    }

The analysis of the existing regions of a tabular dataset is provided in a **SPATA Data Card**, using its target labels.

The analysis of all possible regions of an ML model's decision boundaries is provided in a **SPATA Model Card**, using its predictions for synthetic data instances.

Since each **projection** of each **feature** can have a different effect across each **class**, individual neutrosophic Scores are calculated with Truth, Indeterminacy and Falsity values.

New fields are added to the JSON structure:

.. code:: python

    {
        "subtype": "datacard" or "modelcard",
        "subhexdigest": hash of DataCard or ModelCard object,
        "info": {
            "n_classes": int,
            "n_instances_generated": int,
            ...
        },
        "features": {
            f1: {
                "score_min": float,
                "score_max": float,
                "score_mean": float,
                "score_std": float,
                "truth_min": float,
                "truth_max": float,
                "truth_mean": float,
                "truth_std": float,
                "indeterminacy_min": float,
                "indeterminacy_max": float,
                "indeterminacy_mean": float,
                "indeterminacy_std": float,
                "falsity_min": float,
                "falsity_max": float,
                "falsity_mean": float,
                "falsity_std": float,
                ...
            },
            ...
        },
        "classes": {
            k1: {
                "name": str,
                "init": "inferred" or "configured",
                "n_regions": int,
                "region_min": (p1, p1, ...),
                "region_max": (p2, p2, ...),
                "n_instances": int,
                "n_instances_generated": int,
                "score_min": float,
                "score_max": float,
                "score_mean": float,
                "score_std": float,
                "truth_min": float,
                "truth_max": float,
                "truth_mean": float,
                "truth_std": float,
                "indeterminacy_min": float,
                "indeterminacy_max": float,
                "indeterminacy_mean": float,
                "indeterminacy_std": float,
                "falsity_min": float,
                "falsity_max": float,
                "falsity_mean": float,
                "falsity_std": float,
            },
            k2: { ... },
            ...
        },
        "projections": {
            f1: {
                p1: {
                    "n_instances_generated": int,
                    "class_projections": {
                        k1: {
                            "score": float,
                            "truth": float,
                            "indeterminacy": float,
                            "falsity": float,
                        },
                        k2: { ... },
                        ...
                    },
                    ...
                },
                ...
            },
            ...
        },
        "regions": {
            (p1, p1, ...): {
                "n_instances_generated": int,
                "class_regions": {
                    k1: {
                        "n_instances": int,
                        "n_instances_generated": int,
                    },
                    k2: { ... },
                    ...
                },
                ...
            },
            ...
        }
    }

-----

How to use
----------

This package provides an optimized open-source implementation of SPATA, and a configurable Plotter object for interactive visualization:

.. code:: python

    from spata import Card, Plotter

    from spata.data import DataCard
    from spata.model import ModelCard

You can create, save and visualize the cards:

.. code:: python

    # Create a base card, with a custom granularity for the discrete space
    # Using X_train
    b_card = Card(X_train, granularity=3, name="This is SPATA", n_jobs=False, keep_base=True)

    # Analyze the existing regions of a tabular dataset
    # Using y_train
    d_card = DataCard(b_card, y_train, classification=True)
    
    # Analyze all possible regions of a model's decision boundaries
    # Using model_predict_function
    m_card = ModelCard(b_card, model_predict_function, classification=True)

    # Save in JSON files
    b_json = b_card.save(filepath="./b_card.json")
    d_json = d_card.save(filepath="./d_card.json")
    m_json = m_card.save(filepath="./m_card.json")

    # Visualize in charts, with specific features and/or classes
    b_fig = b_card.plot(plotter=None, features=None)
    d_fig = d_card.plot(plotter=None, features=None, classes=None)
    m_fig = m_card.plot(plotter=None, features=None, classes=None)

You can filter a card's own regions, and also convert new data instances:

.. code:: python

    # Filter regions, with specific features
    uniques, inverse, counts = b_card.unique_regions(
        features=None,
        return_inverse=True, return_counts=True,
    )

    # Filter regions, grouped per class, with specific features and/or classes
    uniques_per_k, inverse_per_k, counts_per_k = d_card.unique_class_regions(
        features=None, classes=None,
        return_inverse=True, return_counts=True,
    )

    # Convert new data instances into regions of the discrete space
    # Using X_test
    new_regions = b_card.convert(X_test)

    # Filter converted regions, grouped per class, with specific features and/or classes
    # Using y_test
    new_uniques_per_k, new_inverse_per_k, new_counts_per_k = d_card.unique_class_regions(
        features=None, classes=None,
        regions=new_regions, y=y_test,
        return_inverse=True, return_counts=True,
    )

You can perform reproducible synthetic data generation:

.. code:: python

    # Generate a full dataset, with all permutated projections
    gen_X_train = b_card.generate(b_card.permutate(), quantity=9, realistic=True)
    
    # Generate for a class, with its specific regions
    gen_X_of_k0 = d_card.generate(d_card.class_regions[0], quantity=9, realistic=True)

    # Generate for converted regions
    gen_X_test = b_card.generate(new_regions, quantity=9, realistic=True)

Note: "class_projections" and "class_regions" dictionaries can be directly accessed as DataCard and ModelCard object attributes, but "n_instances_generated" fields are only available in ModelCard objects.
