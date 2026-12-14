"""spata.model.model_card"""

import json
import numpy as np

from spata.base.card import Card, analyze_recursive
from spata.base.plotter import Plotter


class ModelCard(Card):
    """ModelCard"""

    CONFIG_Y_QUANTITY_DEFAULT = 9
    CONFIG_Y_INFERRED_GRANULARITY_DEFAULT = 1

    CONFIG_C_NAME_DEFAULT = "Class "
    CONFIG_C_NAME_LENGTH = 20

    # ------------------------------

    KEY_I_COUNT_C = "n_classes"
    KEY_I_COUNT_X_GEN = "n_gen_instances"

    KEY_C_INIT = "init"
    KEY_C_NAME = "name"
    KEY_C_COUNT_R = "n_regions"
    KEY_C_MIN_R = "region_min"
    KEY_C_MAX_R = "region_max"
    KEY_C_COUNT_X = "n_instances"

    KEY_C_COUNT_X_GEN = "n_gen_instances"

    KEY_F_CF = "class_features"

    KEY_P_COUNT_X_GEN = "n_gen_instances"

    KEY_P_CP = "class_projections"
    KEY_CP_N_SCORE = "score"
    KEY_CP_N_T = "truth"
    KEY_CP_N_I = "indeterminacy"
    KEY_CP_N_F = "falsity"

    KEY_R_COUNT_X_GEN = "n_gen_instances"

    KEY_R_CR = "class_regions"
    KEY_CR_COUNT_X = "n_instances"

    KEY_CR_COUNT_X_GEN = "n_gen_instances"

    KEY_N_SCORE_ABS_MEAN = "score_abs_mean"
    KEY_N_SCORE_ABS_STD = "score_abs_std"
    KEY_N_SCORE_ABS_MIN = "score_abs_min"
    KEY_N_SCORE_ABS_MAX = "score_abs_max"
    KEY_N_SCORE_SIG_MEAN = "score_sig_mean"
    KEY_N_SCORE_SIG_STD = "score_sig_std"
    KEY_N_SCORE_SIG_MIN = "score_sig_min"
    KEY_N_SCORE_SIG_MAX = "score_sig_max"
    KEY_N_T_MEAN = "truth_mean"
    KEY_N_T_STD = "truth_std"
    KEY_N_T_MIN = "truth_min"
    KEY_N_T_MAX = "truth_max"
    KEY_N_I_MEAN = "indeterminacy_mean"
    KEY_N_I_STD = "indeterminacy_std"
    KEY_N_I_MIN = "indeterminacy_min"
    KEY_N_I_MAX = "indeterminacy_max"
    KEY_N_F_MEAN = "falsity_mean"
    KEY_N_F_STD = "falsity_std"
    KEY_N_F_MIN = "falsity_min"
    KEY_N_F_MAX = "falsity_max"

    # ------------------------------

    VAL_C_INIT_CONFIGURED = "configured"
    VAL_C_INIT_INFERRED = "inferred"

    VALS_C_INIT = (
        VAL_C_INIT_CONFIGURED,
        VAL_C_INIT_INFERRED,
    )

    # ------------------------------

    SELECT_CRITERIA = {
        KEY_N_SCORE_ABS_MEAN: KEY_CP_N_SCORE,
        KEY_N_SCORE_ABS_STD: KEY_CP_N_SCORE,
        KEY_N_SCORE_ABS_MIN: KEY_CP_N_SCORE,
        KEY_N_SCORE_ABS_MAX: KEY_CP_N_SCORE,
        KEY_N_SCORE_SIG_MEAN: KEY_CP_N_SCORE,
        KEY_N_SCORE_SIG_STD: KEY_CP_N_SCORE,
        KEY_N_SCORE_SIG_MIN: KEY_CP_N_SCORE,
        KEY_N_SCORE_SIG_MAX: KEY_CP_N_SCORE,
        KEY_N_T_MEAN: KEY_CP_N_T,
        KEY_N_T_STD: KEY_CP_N_T,
        KEY_N_T_MIN: KEY_CP_N_T,
        KEY_N_T_MAX: KEY_CP_N_T,
        KEY_N_I_MEAN: KEY_CP_N_I,
        KEY_N_I_STD: KEY_CP_N_I,
        KEY_N_I_MIN: KEY_CP_N_I,
        KEY_N_I_MAX: KEY_CP_N_I,
        KEY_N_F_MEAN: KEY_CP_N_F,
        KEY_N_F_STD: KEY_CP_N_F,
        KEY_N_F_MIN: KEY_CP_N_F,
        KEY_N_F_MAX: KEY_CP_N_F,
    }

    # ------------------------------

    def __init__(
        self,
        X,
        model_fn=None,
        model_gen_quantity=None,
        cnames=None,
        classification=True,
        **kwargs,
    ):

        if cnames is not None:
            try:
                cnames = [str(item) for item in cnames]
            except Exception as e:
                raise TypeError(
                    "The 'cnames' argument must be an array-like of feature names"
                ) from e

        try:
            classification = bool(classification)
        except Exception as e:
            raise TypeError("The 'classification' argument must be a boolean") from e

        # ------------------------------

        if model_gen_quantity is None:
            model_gen_quantity = self.CONFIG_Y_QUANTITY_DEFAULT

        else:
            try:
                model_gen_quantity = int(model_gen_quantity)
            except Exception as e:
                raise TypeError(
                    "The 'model_gen_quantity' argument must be an integer value"
                ) from e

            if model_gen_quantity < 1:
                raise ValueError(
                    "The 'model_gen_quantity' argument must be 1 or higher"
                )

        # ------------------------------

        # Enforce 'keep_base'=True so that 'self.base' is available
        kwargs["keep_base"] = True
        super().__init__(X, **kwargs)

        # ------------------------------

        if isinstance(X, ModelCard):
            self.__init_from_dict(
                X.info,
                X.classes,
                X.features,
                X.class_features,
                X.projections,
                X.class_projections,
                X.regions,
                X.class_regions,
                cnames,
                dict_is_standalone=True,
            )

        elif isinstance(X, dict) and "type" in X and X["type"] == "spata":
            if "subtype" in X and X["subtype"] == "modelcard":
                try:
                    X_classes = {int(k): kdict for k, kdict in X["classes"].items()}
                except Exception as e:
                    raise ValueError(
                        "The 'classes' attribute must contain integer-only class indices"
                    ) from e

                self.__init_from_dict(
                    self.base["info"],
                    X_classes,
                    self.base["features"],
                    self.base["features"],
                    self.base["projections"],
                    self.base["projections"],
                    self.base["regions"],
                    self.base["regions"],
                    cnames,
                    dict_is_standalone=False,
                )
            else:
                raise TypeError(
                    "The provided JSON/dictionary does not contain a valid ModelCard subtype."
                    + " First, you should create a base Card with the JSON/dictionary."
                    + " Afterwards, you can create a ModelCard with the base Card and additional arguments"
                )
        else:
            self.__init_from_input(
                self.base,
                model_fn,
                model_gen_quantity,
                cnames,
                y_is_classification=classification,
            )

        # Ensure that 'self.base' is always removed in final ModelCard
        delattr(self, "base")

    # ------------------------------

    def __eq__(self, other):
        if not isinstance(other, self.__class__):
            return False

        if self.hexdigest() != other.hexdigest():
            return False

        if self.subhexdigest() != other.subhexdigest():
            return False

        return True

    # ------------------------------

    def subhexdigest(self):
        if not hasattr(self, "__subhexdigest"):
            from hashlib import sha3_256

            str_class_regions = {
                k: {str(r): rdict for r, rdict in krdict.items()}
                for k, krdict in self.class_regions.items()
            }

            obj = sha3_256()
            obj.update(
                json.dumps(
                    self.class_features,
                    sort_keys=True,
                ).encode("utf-8")
            )
            obj.update(
                json.dumps(
                    self.class_projections,
                    sort_keys=True,
                ).encode("utf-8")
            )
            obj.update(
                json.dumps(
                    str_class_regions,
                    sort_keys=True,
                ).encode("utf-8")
            )

            self.__subhexdigest = obj.hexdigest()

        return self.__subhexdigest

    # ------------------------------

    def save(self, filepath=None):
        res = super().save(filepath=None)

        res["subtype"] = "modelcard"
        res["subhexdigest"] = self.subhexdigest()

        res["info"][self.KEY_I_COUNT_C] = self.info[self.KEY_I_COUNT_C]
        res["info"][self.KEY_I_COUNT_X_GEN] = self.info[self.KEY_I_COUNT_X_GEN]

        res["classes"] = {
            k: {
                self.KEY_C_INIT: kdict[self.KEY_C_INIT],
                self.KEY_C_NAME: kdict[self.KEY_C_NAME],
                self.KEY_C_COUNT_R: kdict[self.KEY_C_COUNT_R],
                self.KEY_C_MIN_R: str(kdict[self.KEY_C_MIN_R]),
                self.KEY_C_MAX_R: str(kdict[self.KEY_C_MAX_R]),
                self.KEY_C_COUNT_X: kdict[self.KEY_C_COUNT_X],
                self.KEY_C_COUNT_X_GEN: kdict[self.KEY_C_COUNT_X_GEN],
                self.KEY_N_SCORE_ABS_MEAN: kdict[self.KEY_N_SCORE_ABS_MEAN],
                self.KEY_N_SCORE_ABS_STD: kdict[self.KEY_N_SCORE_ABS_STD],
                self.KEY_N_SCORE_ABS_MIN: kdict[self.KEY_N_SCORE_ABS_MIN],
                self.KEY_N_SCORE_ABS_MAX: kdict[self.KEY_N_SCORE_ABS_MAX],
                self.KEY_N_SCORE_SIG_MEAN: kdict[self.KEY_N_SCORE_SIG_MEAN],
                self.KEY_N_SCORE_SIG_STD: kdict[self.KEY_N_SCORE_SIG_STD],
                self.KEY_N_SCORE_SIG_MIN: kdict[self.KEY_N_SCORE_SIG_MIN],
                self.KEY_N_SCORE_SIG_MAX: kdict[self.KEY_N_SCORE_SIG_MAX],
                self.KEY_N_T_MEAN: kdict[self.KEY_N_T_MEAN],
                self.KEY_N_T_STD: kdict[self.KEY_N_T_STD],
                self.KEY_N_T_MIN: kdict[self.KEY_N_T_MIN],
                self.KEY_N_T_MAX: kdict[self.KEY_N_T_MAX],
                self.KEY_N_I_MEAN: kdict[self.KEY_N_I_MEAN],
                self.KEY_N_I_STD: kdict[self.KEY_N_I_STD],
                self.KEY_N_I_MIN: kdict[self.KEY_N_I_MIN],
                self.KEY_N_I_MAX: kdict[self.KEY_N_I_MAX],
                self.KEY_N_F_MEAN: kdict[self.KEY_N_F_MEAN],
                self.KEY_N_F_STD: kdict[self.KEY_N_F_STD],
                self.KEY_N_F_MIN: kdict[self.KEY_N_F_MIN],
                self.KEY_N_F_MAX: kdict[self.KEY_N_F_MAX],
            }
            for k, kdict in self.classes.items()
        }

        for j, jdict in self.features.items():
            res["features"][j][self.KEY_N_SCORE_ABS_MEAN] = jdict[
                self.KEY_N_SCORE_ABS_MEAN
            ]
            res["features"][j][self.KEY_N_SCORE_ABS_STD] = jdict[
                self.KEY_N_SCORE_ABS_STD
            ]
            res["features"][j][self.KEY_N_SCORE_ABS_MIN] = jdict[
                self.KEY_N_SCORE_ABS_MIN
            ]
            res["features"][j][self.KEY_N_SCORE_ABS_MAX] = jdict[
                self.KEY_N_SCORE_ABS_MAX
            ]
            res["features"][j][self.KEY_N_SCORE_SIG_MEAN] = jdict[
                self.KEY_N_SCORE_SIG_MEAN
            ]
            res["features"][j][self.KEY_N_SCORE_SIG_STD] = jdict[
                self.KEY_N_SCORE_SIG_STD
            ]
            res["features"][j][self.KEY_N_SCORE_SIG_MIN] = jdict[
                self.KEY_N_SCORE_SIG_MIN
            ]
            res["features"][j][self.KEY_N_SCORE_SIG_MAX] = jdict[
                self.KEY_N_SCORE_SIG_MAX
            ]
            res["features"][j][self.KEY_N_T_MEAN] = jdict[self.KEY_N_T_MEAN]
            res["features"][j][self.KEY_N_T_STD] = jdict[self.KEY_N_T_STD]
            res["features"][j][self.KEY_N_T_MIN] = jdict[self.KEY_N_T_MIN]
            res["features"][j][self.KEY_N_T_MAX] = jdict[self.KEY_N_T_MAX]
            res["features"][j][self.KEY_N_I_MEAN] = jdict[self.KEY_N_I_MEAN]
            res["features"][j][self.KEY_N_I_STD] = jdict[self.KEY_N_I_STD]
            res["features"][j][self.KEY_N_I_MIN] = jdict[self.KEY_N_I_MIN]
            res["features"][j][self.KEY_N_I_MAX] = jdict[self.KEY_N_I_MAX]
            res["features"][j][self.KEY_N_F_MEAN] = jdict[self.KEY_N_F_MEAN]
            res["features"][j][self.KEY_N_F_STD] = jdict[self.KEY_N_F_STD]
            res["features"][j][self.KEY_N_F_MIN] = jdict[self.KEY_N_F_MIN]
            res["features"][j][self.KEY_N_F_MAX] = jdict[self.KEY_N_F_MAX]

            res["features"][j][self.KEY_F_CF] = {
                k: {
                    self.KEY_N_SCORE_ABS_MEAN: self.class_features[k][j][
                        self.KEY_N_SCORE_ABS_MEAN
                    ],
                    self.KEY_N_SCORE_ABS_STD: self.class_features[k][j][
                        self.KEY_N_SCORE_ABS_STD
                    ],
                    self.KEY_N_SCORE_ABS_MIN: self.class_features[k][j][
                        self.KEY_N_SCORE_ABS_MIN
                    ],
                    self.KEY_N_SCORE_ABS_MAX: self.class_features[k][j][
                        self.KEY_N_SCORE_ABS_MAX
                    ],
                    self.KEY_N_SCORE_SIG_MEAN: self.class_features[k][j][
                        self.KEY_N_SCORE_SIG_MEAN
                    ],
                    self.KEY_N_SCORE_SIG_STD: self.class_features[k][j][
                        self.KEY_N_SCORE_SIG_STD
                    ],
                    self.KEY_N_SCORE_SIG_MIN: self.class_features[k][j][
                        self.KEY_N_SCORE_SIG_MIN
                    ],
                    self.KEY_N_SCORE_SIG_MAX: self.class_features[k][j][
                        self.KEY_N_SCORE_SIG_MAX
                    ],
                    self.KEY_N_T_MEAN: self.class_features[k][j][self.KEY_N_T_MEAN],
                    self.KEY_N_T_STD: self.class_features[k][j][self.KEY_N_T_STD],
                    self.KEY_N_T_MIN: self.class_features[k][j][self.KEY_N_T_MIN],
                    self.KEY_N_T_MAX: self.class_features[k][j][self.KEY_N_T_MAX],
                    self.KEY_N_I_MEAN: self.class_features[k][j][self.KEY_N_I_MEAN],
                    self.KEY_N_I_STD: self.class_features[k][j][self.KEY_N_I_STD],
                    self.KEY_N_I_MIN: self.class_features[k][j][self.KEY_N_I_MIN],
                    self.KEY_N_I_MAX: self.class_features[k][j][self.KEY_N_I_MAX],
                    self.KEY_N_F_MEAN: self.class_features[k][j][self.KEY_N_F_MEAN],
                    self.KEY_N_F_STD: self.class_features[k][j][self.KEY_N_F_STD],
                    self.KEY_N_F_MIN: self.class_features[k][j][self.KEY_N_F_MIN],
                    self.KEY_N_F_MAX: self.class_features[k][j][self.KEY_N_F_MAX],
                }
                for k in self.class_features
                if j in self.class_features[k]
            }

        for j, jpdict in self.projections.items():
            for p, pdict in jpdict.items():

                res["projections"][j][p][self.KEY_P_COUNT_X_GEN] = pdict[
                    self.KEY_P_COUNT_X_GEN
                ]

                res["projections"][j][p][self.KEY_P_CP] = {
                    k: {
                        self.KEY_CP_N_SCORE: self.class_projections[k][j][p][
                            self.KEY_CP_N_SCORE
                        ],
                        self.KEY_CP_N_T: self.class_projections[k][j][p][
                            self.KEY_CP_N_T
                        ],
                        self.KEY_CP_N_I: self.class_projections[k][j][p][
                            self.KEY_CP_N_I
                        ],
                        self.KEY_CP_N_F: self.class_projections[k][j][p][
                            self.KEY_CP_N_F
                        ],
                    }
                    for k in self.class_projections
                    if p in self.class_projections[k][j]
                }

        for r, rdict in self.regions.items():
            rstr = str(r)

            res["regions"][rstr][self.KEY_R_COUNT_X_GEN] = rdict[self.KEY_R_COUNT_X_GEN]

            res["regions"][rstr][self.KEY_R_CR] = {
                k: {
                    self.KEY_CR_COUNT_X: self.class_regions[k][r][self.KEY_CR_COUNT_X],
                    self.KEY_CR_COUNT_X_GEN: self.class_regions[k][r][
                        self.KEY_CR_COUNT_X_GEN
                    ],
                }
                for k in self.class_regions
                if r in self.class_regions[k]
            }

        if filepath is not None:
            try:
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(res, f, sort_keys=True)

            except Exception as e:
                raise ValueError(
                    "This Card could not be saved to the 'filepath' argument"
                ) from e

        return res

    # ------------------------------

    def plot(self, plotter=None, features=None, classes=None):
        if plotter is None:
            plotter = Plotter()

        elif not isinstance(plotter, Plotter):
            raise TypeError(
                "The 'plotter' argument must be a custom Plotter object,"
                + " or None to use the default plot configuration"
            )

        kregions, kcounts = self.unique_class_regions(
            features=features, classes=classes, return_counts=True
        )

        if features is None:
            features = list(self.features.keys())

        if classes is None:
            classes = list(self.classes.keys())

        alpha_scaling = 0.8 / (
            self.info[self.KEY_I_COUNT_X] + self.info[self.KEY_I_COUNT_X_GEN]
        )

        klines = []

        for miniregions, minicounts in zip(kregions, kcounts):

            minilines = {}

            for r, count in zip(miniregions, minicounts):
                for minij in range(len(features)):
                    minitup = [0 for _ in range(len(features))]

                    if minij == 0:
                        minitup[0] = r[0]
                        minitup[-1] = r[-1]
                    else:
                        minitup[minij - 1] = r[minij - 1]
                        minitup[minij] = r[minij]

                    minitup = tuple(minitup)

                    if minitup in minilines:
                        minilines[minitup] += count
                    else:
                        minilines[minitup] = count

            klines.append(minilines)

        fig = plotter(
            lines=[
                [[item / self._scaling for item in tup] for tup in minilines]
                for minilines in klines
            ],
            alphas=[
                [item * alpha_scaling + 0.2 for item in minilines.values()]
                for minilines in klines
            ],
            vertice_labels=[self.features[int(j)][self.KEY_F_NAME] for j in features],
            button_labels=[self.classes[int(k)][self.KEY_C_NAME] for k in classes],
            verify=False,
        )

        return fig

    # ------------------------------

    def unique_class_regions(
        self,
        regions=None,
        features=None,
        classes=None,
        y=None,
        return_inverse=False,
        return_counts=False,
    ):
        return_inverse = bool(return_inverse)
        return_counts = bool(return_counts)
        lenself = len(self.features)
        kignore = -999

        # Keep all features
        if features is None:
            features = list(self.features.keys())

        # Filter features
        else:
            try:
                features = [int(item) for item in features]
            except Exception as e:
                raise TypeError(
                    "The 'features' argument must be an array-like of feature indices"
                ) from e

            if not features or len(features) > lenself:
                raise ValueError(
                    "The 'features' argument must be an array-like with valid size"
                )

            for j in features:
                if j not in self.features:
                    raise ValueError(
                        "The 'features' argument must contain valid feature indices"
                    )

        # Keep all classes
        if classes is None:
            classes = list(self.classes.keys())

        # Filter classes
        else:
            try:
                classes = [int(item) for item in classes]
            except Exception as e:
                raise TypeError(
                    "The 'classes' argument must be an array-like of class indices"
                ) from e

            if not classes or len(classes) > len(self.classes):
                raise ValueError(
                    "The 'classes' argument must be an array-like with valid size"
                )

            for k in classes:
                if k not in self.classes:
                    raise ValueError(
                        "The 'classes' argument must contain valid class indices"
                    )

        # Use the regions of this Card
        if regions is None:
            # Keep all regions of this Card
            if len(features) == lenself:

                kregions = [list(self.class_regions[k].keys()) for k in classes]

                if return_inverse:
                    kinverse = [
                        list(range(len(self.class_regions[k]))) for k in classes
                    ]

                if return_counts:
                    kcounts = [
                        [
                            rdict[self.KEY_CR_COUNT_X] + rdict[self.KEY_CR_COUNT_X_GEN]
                            for rdict in self.class_regions[k].values()
                        ]
                        for k in classes
                    ]

            # Filter regions of this Card
            else:
                kregions = []
                if return_inverse:
                    kinverse = []
                if return_counts:
                    kcounts = []

                for k in classes:
                    miniregions = {}

                    if return_inverse:
                        miniinverse = []
                    if return_counts:
                        minicounts = []

                    i = 0
                    for r in self.class_regions[k]:
                        tup = tuple(r[j] for j in features)

                        if tup in miniregions:
                            if return_inverse:
                                miniinverse.append(miniregions[tup])
                            if return_counts:
                                minicounts[miniregions[tup]] += (
                                    self.class_regions[k][r][self.KEY_CR_COUNT_X]
                                    + self.class_regions[k][r][self.KEY_CR_COUNT_X_GEN]
                                )
                        else:
                            miniregions[tup] = i
                            if return_inverse:
                                miniinverse.append(i)
                            if return_counts:
                                minicounts.append(
                                    self.class_regions[k][r][self.KEY_CR_COUNT_X]
                                    + self.class_regions[k][r][self.KEY_CR_COUNT_X_GEN]
                                )
                            i += 1

                    kregions.append(list(miniregions.keys()))
                    if return_inverse:
                        kinverse.append(miniinverse)
                    if return_counts:
                        kcounts.append(minicounts)

            if return_inverse and return_counts:
                return kregions, kinverse, kcounts
            elif return_inverse:
                return kregions, kinverse
            elif return_counts:
                return kregions, kcounts

            return kregions

        # Use given regions, checking given y
        if y is not None:
            try:
                y = np.array(y, dtype=int, copy=None, ndmin=1)
            except Exception as e:
                raise TypeError(
                    "The 'y' argument must be a 1D array-like in the (n_regions, ) shape"
                ) from e

            if y.shape[0] != len(regions):
                raise ValueError(
                    "When a 2D array-like is provided in the 'regions' argument,"
                    + " the 'y' argument must be None or a 1D array-like"
                    + " with a class index for each region"
                )

            left = np.searchsorted(classes, y, side="left")
            right = np.searchsorted(classes, y, side="right")

            y = np.where(left != right, left, kignore)

        # Use given regions of list/tuple/dict argument
        if isinstance(regions, (list, tuple, dict)):
            if not regions:
                raise ValueError(
                    "The 'regions' argument must be None or a 2D array-like"
                    + " in the (n_regions, n_features) shape"
                )

            # Use default class index
            if y is None:

                miniregions = {}

                if return_inverse:
                    miniinverse = []
                if return_counts:
                    minicounts = []

                i = 0

                # Keep all regions of list/tuple/dict argument
                if len(features) == lenself:
                    for r in regions:
                        # Enforce simple filter to match features
                        if len(r) > lenself:
                            r = r[:lenself]

                        r = tuple(r)

                        if r in miniregions:
                            if return_inverse:
                                miniinverse.append(miniregions[r])
                            if return_counts:
                                minicounts[miniregions[r]] += 1
                        else:
                            miniregions[r] = i
                            if return_inverse:
                                miniinverse.append(i)
                            if return_counts:
                                minicounts.append(1)
                            i += 1

                # Filter regions of list/tuple/dict argument
                else:
                    for r in regions:
                        # Filter by features
                        tup = tuple(r[j] for j in features)

                        if tup in miniregions:
                            if return_inverse:
                                miniinverse.append(miniregions[tup])
                            if return_counts:
                                minicounts[miniregions[tup]] += 1
                        else:
                            miniregions[tup] = i
                            if return_inverse:
                                miniinverse.append(i)
                            if return_counts:
                                minicounts.append(1)
                            i += 1

                miniregions = list(miniregions.keys())

                if return_inverse and return_counts:
                    return [miniregions], [miniinverse], [minicounts]
                elif return_inverse:
                    return [miniregions], [miniinverse]
                elif return_counts:
                    return [miniregions], [minicounts]

                return [miniregions]

            # Use class indices from given y
            # kregions as a temporary dict
            kregions = [{} for _ in range(len(classes))]

            if return_inverse:
                kinverse = [[] for _ in range(len(classes))]
            if return_counts:
                kcounts = [[] for _ in range(len(classes))]

            ki = [0 for _ in range(len(classes))]

            # Keep all regions of list/tuple/dict argument
            if len(features) == lenself:
                for r, k in zip(regions, y):
                    # Filter by classes
                    if k != kignore:
                        # Enforce simple filter to match features
                        if len(r) > lenself:
                            r = r[:lenself]

                        r = tuple(r)

                        if r in kregions[k]:
                            if return_inverse:
                                kinverse[k].append(kregions[k][r])
                            if return_counts:
                                kcounts[k][kregions[k][r]] += 1
                        else:
                            kregions[k][r] = ki[k]
                            if return_inverse:
                                kinverse[k].append(ki[k])
                            if return_counts:
                                kcounts[k].append(1)
                            ki[k] += 1

            # Filter regions of list/tuple/dict argument
            else:
                for r, k in zip(regions, y):
                    # Filter by classes
                    if k != kignore:
                        # Filter by features
                        tup = tuple(r[j] for j in features)

                        if tup in kregions[k]:
                            if return_inverse:
                                kinverse[k].append(kregions[k][tup])
                            if return_counts:
                                kcounts[k][kregions[k][tup]] += 1
                        else:
                            kregions[k][tup] = ki[k]
                            if return_inverse:
                                kinverse[k].append(ki[k])
                            if return_counts:
                                kcounts[k].append(1)
                            ki[k] += 1

            kregions = [list(miniregions.keys()) for miniregions in kregions]

            if return_inverse and return_counts:
                return kregions, kinverse, kcounts
            elif return_inverse:
                return kregions, kinverse
            elif return_counts:
                return kregions, kcounts

            return kregions

        # Use given regions of ndarray argument
        elif isinstance(regions, np.ndarray):
            if len(regions.shape) != 2 or regions.shape[0] == 0:
                raise TypeError(
                    "The 'regions' argument must be None or a 2D array-like"
                    + " in the (n_regions, n_features) shape"
                )

            # Filter regions of ndarray argument
            if len(features) != lenself:
                regions = regions[:, features]

            # Keep all regions of ndarray argument
            # Enforce simple filter to match features
            elif regions.shape[1] > lenself:
                regions = regions[:, :lenself]

            # Use default class index
            if y is None:
                res = np.unique(
                    regions,
                    return_index=True,
                    return_inverse=bool(return_inverse),
                    return_counts=bool(return_counts),
                    axis=0,
                    sorted=False,
                )

                order = np.argsort(res[1])
                miniregions = [
                    tuple(r.tolist()) for r in np.take(res[0], order, axis=0)
                ]

                if return_inverse:
                    temp = np.empty_like(order)
                    temp[order] = np.arange(len(order))
                    miniinverse = temp[res[2]].tolist()

                    if return_counts:
                        return miniregions, miniinverse, res[3][order].tolist()

                    return miniregions, miniinverse

                elif return_counts:
                    return miniregions, res[2][order].tolist()

                return miniregions

            # Use class indices from given y
            # kregions as a list
            kregions = [[] for _ in range(len(classes))]

            if return_inverse:
                kinverse = [[] for _ in range(len(classes))]
            if return_counts:
                kcounts = [[] for _ in range(len(classes))]

            for k in range(len(classes)):
                # Filter by classes
                filtered = regions[y == k]

                if filtered.size != 0:
                    res = np.unique(
                        filtered,
                        return_index=True,
                        return_inverse=bool(return_inverse),
                        return_counts=bool(return_counts),
                        axis=0,
                        sorted=False,
                    )

                    order = np.argsort(res[1])
                    kregions[k] = [
                        tuple(r.tolist()) for r in np.take(res[0], order, axis=0)
                    ]

                    if return_inverse:
                        temp = np.empty_like(order)
                        temp[order] = np.arange(len(order))
                        kinverse[k] = temp[res[2]].tolist()

                        if return_counts:
                            kcounts[k] = res[3][order].tolist()

                    elif return_counts:
                        kcounts[k] = res[2][order].tolist()

            if return_inverse and return_counts:
                return kregions, kinverse, kcounts
            elif return_inverse:
                return kregions, kinverse
            elif return_counts:
                return kregions, kcounts

            return kregions

        # Invalid regions argument
        else:
            raise TypeError(
                "The 'regions' argument must be None or a 2D array-like"
                + " in the (n_regions, n_features) shape"
            )

    # ------------------------------

    def select_features(
        self,
        quantity=0.1,
        select_criteria="score_abs_mean",
        select_highest=True,
        return_by_class=False,
        return_by_projection=False,
    ):
        return_by_class = bool(return_by_class)
        return_by_projection = bool(return_by_projection)
        select_highest = bool(select_highest)

        if isinstance(quantity, int):
            quantity_is_float = False
        else:
            quantity_is_float = True
            try:
                quantity = float(quantity)
            except Exception as e:
                raise TypeError(
                    "The 'quantity' argument must be either"
                    + " a float in the ]0, 1] interval, or an integer >= 1 and <= n_features"
                ) from e

        if quantity_is_float:
            if quantity <= 0.0 or quantity > 1.0:
                raise ValueError(
                    "The 'quantity' argument must be in the ]0, 1] interval"
                    + " when provided as a float"
                )
        else:
            if quantity < 1 or quantity > len(self.features):
                raise ValueError(
                    "The 'quantity' argument must be >= 1 and <= n_features"
                    + " when provided as an integer"
                )

        # ------------------------------

        if select_criteria in self.SELECT_CRITERIA:
            select_crit_p = self.SELECT_CRITERIA[select_criteria]
        else:
            raise ValueError(
                "The 'select_criteria' argument must match one of the fields"
                + " provided by this Card (e.g. 'score_abs_mean', 'indeterminacy_min',...)"
            )

        # ------------------------------

        resj = np.array(
            [(j, jdict[select_criteria]) for j, jdict in self.features.items()]
        )

        if quantity_is_float:
            quantj = min(
                resj.shape[0],
                max(1, int(round(quantity * resj.shape[0]))),
            )
        else:
            quantj = quantity

        if select_highest:
            idx = np.argpartition(resj[:, -1], -quantj)[-quantj:]
            resj = resj[idx][resj[idx, -1].argsort()[::-1]]
        else:
            idx = np.argpartition(resj[:, -1], quantj - 1)[:quantj]
            resj = resj[idx][resj[idx, -1].argsort()]

        # ------------------------------

        if return_by_class:
            resjk = np.array(
                [
                    (j, k, kjtifdict[select_criteria])
                    for k, kdict in self.class_features.items()
                    for j, kjtifdict in kdict.items()
                ]
            )

            if quantity_is_float:
                quantjk = min(
                    resjk.shape[0],
                    max(1, int(round(quantity * resjk.shape[0]))),
                )
            else:
                quantjk = quantity

            if select_highest:
                idx = np.argpartition(resjk[:, -1], -quantjk)[-quantjk:]
                resjk = resjk[idx][resjk[idx, -1].argsort()[::-1]]
            else:
                idx = np.argpartition(resjk[:, -1], quantjk - 1)[:quantjk]
                resjk = resjk[idx][resjk[idx, -1].argsort()]

        # ------------------------------

        if return_by_projection:
            resjkp = np.array(
                [
                    (j, k, p, pdict[select_crit_p])
                    for k, kjpdict in self.class_projections.items()
                    for j, jpdict in kjpdict.items()
                    for p, pdict in jpdict.items()
                    if len(str(p)) == self.info[self.KEY_I_GRANULARITY]
                ]
            )

            if quantity_is_float:
                quantjkp = min(
                    resjkp.shape[0],
                    max(1, int(round(quantity * resjkp.shape[0]))),
                )
            else:
                quantjkp = quantity

            if select_highest:
                idx = np.argpartition(resjkp[:, -1], -quantjkp)[-quantjkp:]
                resjkp = resjkp[idx][resjkp[idx, -1].argsort()[::-1]]
            else:
                idx = np.argpartition(resjkp[:, -1], quantjkp - 1)[:quantjkp]
                resjkp = resjkp[idx][resjkp[idx, -1].argsort()]

        # ------------------------------

        if return_by_class and return_by_projection:
            return resj, resjk, resjkp
        elif return_by_class:
            return resj, resjk
        elif return_by_projection:
            return resj, resjkp

        return resj

    # ------------------------------

    def predict(self, X, return_list=False):
        try:
            return_list = bool(return_list)
        except Exception as e:
            raise TypeError("The 'return_list' argument must be a boolean") from e

        # The return_list argument to the convert function must be True here
        X = self.convert(X, return_list=True)

        if return_list:
            res = []
            for r in X:
                temp = {
                    k: kdict[r][self.KEY_CR_COUNT_X] + kdict[r][self.KEY_CR_COUNT_X_GEN]
                    for k, kdict in self.class_regions.items()
                    if r in kdict
                }
                res.append(max(temp, key=temp.get))

        else:
            res = np.empty(shape=(len(X),), dtype=int)
            for i, r in enumerate(X):
                temp = {
                    k: kdict[r][self.KEY_CR_COUNT_X] + kdict[r][self.KEY_CR_COUNT_X_GEN]
                    for k, kdict in self.class_regions.items()
                    if r in kdict
                }
                res[i] = max(temp, key=temp.get)

        return res

    # ------------------------------

    def __init_from_dict(
        self,
        X_info,
        X_classes,
        X_features,
        X_class_features,
        X_projections,
        X_class_projections,
        X_regions,
        X_class_regions,
        cnames,
        dict_is_standalone,
    ):

        if cnames is None:
            self.classes = {
                k: {
                    self.KEY_C_NAME: kdict[self.KEY_C_NAME][
                        : self.CONFIG_C_NAME_LENGTH
                    ],
                    self.KEY_C_INIT: str(kdict[self.KEY_C_INIT]),
                    self.KEY_C_COUNT_X: int(kdict[self.KEY_C_COUNT_X]),
                    self.KEY_C_COUNT_X_GEN: int(kdict[self.KEY_C_COUNT_X_GEN]),
                }
                for k, kdict in X_classes.items()
            }

        else:
            if len(cnames) != len(X_classes):
                raise ValueError(
                    "The 'cnames' argument must be an array-like"
                    + " of class names in the (n_classes, ) shape,"
                    + " where n_classes matches the provided Card"
                )

            self.classes = {
                k: {
                    self.KEY_C_NAME: cnames[: self.CONFIG_C_NAME_LENGTH],
                    self.KEY_C_INIT: str(kdict[self.KEY_C_INIT]),
                    self.KEY_C_COUNT_X: int(kdict[self.KEY_C_COUNT_X]),
                    self.KEY_C_COUNT_X_GEN: int(kdict[self.KEY_C_COUNT_X_GEN]),
                }
                for k, kdict in X_classes.items()
            }

        self.info[self.KEY_I_COUNT_C] = int(X_info[self.KEY_I_COUNT_C])
        self.info[self.KEY_I_COUNT_X_GEN] = int(X_info[self.KEY_I_COUNT_X_GEN])

        # ------------------------------

        self.class_projections = {
            k: {j: {} for j in self.features} for k in self.classes
        }

        if self._downscaling == 1:
            # Without downscaling

            self.class_features = {
                k: {j: {} for j in self.features} for k in self.classes
            }

            if dict_is_standalone:
                # Without downscaling, using standalone 'class_features' and 'class_projections' dicts

                for k, kdict in self.classes.items():

                    kdict[self.KEY_N_T_MIN] = X_classes[k][self.KEY_N_T_MIN]
                    kdict[self.KEY_N_T_MAX] = X_classes[k][self.KEY_N_T_MAX]
                    kdict[self.KEY_N_T_MEAN] = X_classes[k][self.KEY_N_T_MEAN]
                    kdict[self.KEY_N_T_STD] = X_classes[k][self.KEY_N_T_STD]
                    kdict[self.KEY_N_I_MIN] = X_classes[k][self.KEY_N_I_MIN]
                    kdict[self.KEY_N_I_MAX] = X_classes[k][self.KEY_N_I_MAX]
                    kdict[self.KEY_N_I_MEAN] = X_classes[k][self.KEY_N_I_MEAN]
                    kdict[self.KEY_N_I_STD] = X_classes[k][self.KEY_N_I_STD]
                    kdict[self.KEY_N_F_MIN] = X_classes[k][self.KEY_N_F_MIN]
                    kdict[self.KEY_N_F_MAX] = X_classes[k][self.KEY_N_F_MAX]
                    kdict[self.KEY_N_F_MEAN] = X_classes[k][self.KEY_N_F_MEAN]
                    kdict[self.KEY_N_F_STD] = X_classes[k][self.KEY_N_F_STD]

                    kdict[self.KEY_N_SCORE_SIG_MIN] = X_classes[k][
                        self.KEY_N_SCORE_SIG_MIN
                    ]
                    kdict[self.KEY_N_SCORE_SIG_MAX] = X_classes[k][
                        self.KEY_N_SCORE_SIG_MAX
                    ]
                    kdict[self.KEY_N_SCORE_SIG_MEAN] = X_classes[k][
                        self.KEY_N_SCORE_SIG_MEAN
                    ]
                    kdict[self.KEY_N_SCORE_SIG_STD] = X_classes[k][
                        self.KEY_N_SCORE_SIG_STD
                    ]
                    kdict[self.KEY_N_SCORE_ABS_MIN] = X_classes[k][
                        self.KEY_N_SCORE_ABS_MIN
                    ]
                    kdict[self.KEY_N_SCORE_ABS_MAX] = X_classes[k][
                        self.KEY_N_SCORE_ABS_MAX
                    ]
                    kdict[self.KEY_N_SCORE_ABS_MEAN] = X_classes[k][
                        self.KEY_N_SCORE_ABS_MEAN
                    ]
                    kdict[self.KEY_N_SCORE_ABS_STD] = X_classes[k][
                        self.KEY_N_SCORE_ABS_STD
                    ]

                    for j, kjtifdict in self.class_features[k].items():

                        kjtifdict[self.KEY_N_T_MIN] = X_class_features[k][j][
                            self.KEY_N_T_MIN
                        ]
                        kjtifdict[self.KEY_N_T_MAX] = X_class_features[k][j][
                            self.KEY_N_T_MAX
                        ]
                        kjtifdict[self.KEY_N_T_MEAN] = X_class_features[k][j][
                            self.KEY_N_T_MEAN
                        ]
                        kjtifdict[self.KEY_N_T_STD] = X_class_features[k][j][
                            self.KEY_N_T_STD
                        ]
                        kjtifdict[self.KEY_N_I_MIN] = X_class_features[k][j][
                            self.KEY_N_I_MIN
                        ]
                        kjtifdict[self.KEY_N_I_MAX] = X_class_features[k][j][
                            self.KEY_N_I_MAX
                        ]
                        kjtifdict[self.KEY_N_I_MEAN] = X_class_features[k][j][
                            self.KEY_N_I_MEAN
                        ]
                        kjtifdict[self.KEY_N_I_STD] = X_class_features[k][j][
                            self.KEY_N_I_STD
                        ]
                        kjtifdict[self.KEY_N_F_MIN] = X_class_features[k][j][
                            self.KEY_N_F_MIN
                        ]
                        kjtifdict[self.KEY_N_F_MAX] = X_class_features[k][j][
                            self.KEY_N_F_MAX
                        ]
                        kjtifdict[self.KEY_N_F_MEAN] = X_class_features[k][j][
                            self.KEY_N_F_MEAN
                        ]
                        kjtifdict[self.KEY_N_F_STD] = X_class_features[k][j][
                            self.KEY_N_F_STD
                        ]

                        kjtifdict[self.KEY_N_SCORE_SIG_MIN] = X_class_features[k][j][
                            self.KEY_N_SCORE_SIG_MIN
                        ]
                        kjtifdict[self.KEY_N_SCORE_SIG_MAX] = X_class_features[k][j][
                            self.KEY_N_SCORE_SIG_MAX
                        ]
                        kjtifdict[self.KEY_N_SCORE_SIG_MEAN] = X_class_features[k][j][
                            self.KEY_N_SCORE_SIG_MEAN
                        ]
                        kjtifdict[self.KEY_N_SCORE_SIG_STD] = X_class_features[k][j][
                            self.KEY_N_SCORE_SIG_STD
                        ]
                        kjtifdict[self.KEY_N_SCORE_ABS_MIN] = X_class_features[k][j][
                            self.KEY_N_SCORE_ABS_MIN
                        ]
                        kjtifdict[self.KEY_N_SCORE_ABS_MAX] = X_class_features[k][j][
                            self.KEY_N_SCORE_ABS_MAX
                        ]
                        kjtifdict[self.KEY_N_SCORE_ABS_MEAN] = X_class_features[k][j][
                            self.KEY_N_SCORE_ABS_MEAN
                        ]
                        kjtifdict[self.KEY_N_SCORE_ABS_STD] = X_class_features[k][j][
                            self.KEY_N_SCORE_ABS_STD
                        ]

                for j, jdict in self.features.items():

                    jdict[self.KEY_N_T_MIN] = X_features[j][self.KEY_N_T_MIN]
                    jdict[self.KEY_N_T_MAX] = X_features[j][self.KEY_N_T_MAX]
                    jdict[self.KEY_N_T_MEAN] = X_features[j][self.KEY_N_T_MEAN]
                    jdict[self.KEY_N_T_STD] = X_features[j][self.KEY_N_T_STD]
                    jdict[self.KEY_N_I_MIN] = X_features[j][self.KEY_N_I_MIN]
                    jdict[self.KEY_N_I_MAX] = X_features[j][self.KEY_N_I_MAX]
                    jdict[self.KEY_N_I_MEAN] = X_features[j][self.KEY_N_I_MEAN]
                    jdict[self.KEY_N_I_STD] = X_features[j][self.KEY_N_I_STD]
                    jdict[self.KEY_N_F_MIN] = X_features[j][self.KEY_N_F_MIN]
                    jdict[self.KEY_N_F_MAX] = X_features[j][self.KEY_N_F_MAX]
                    jdict[self.KEY_N_F_MEAN] = X_features[j][self.KEY_N_F_MEAN]
                    jdict[self.KEY_N_F_STD] = X_features[j][self.KEY_N_F_STD]

                    jdict[self.KEY_N_SCORE_SIG_MIN] = X_features[j][
                        self.KEY_N_SCORE_SIG_MIN
                    ]
                    jdict[self.KEY_N_SCORE_SIG_MAX] = X_features[j][
                        self.KEY_N_SCORE_SIG_MAX
                    ]
                    jdict[self.KEY_N_SCORE_SIG_MEAN] = X_features[j][
                        self.KEY_N_SCORE_SIG_MEAN
                    ]
                    jdict[self.KEY_N_SCORE_SIG_STD] = X_features[j][
                        self.KEY_N_SCORE_SIG_STD
                    ]
                    jdict[self.KEY_N_SCORE_ABS_MIN] = X_features[j][
                        self.KEY_N_SCORE_ABS_MIN
                    ]
                    jdict[self.KEY_N_SCORE_ABS_MAX] = X_features[j][
                        self.KEY_N_SCORE_ABS_MAX
                    ]
                    jdict[self.KEY_N_SCORE_ABS_MEAN] = X_features[j][
                        self.KEY_N_SCORE_ABS_MEAN
                    ]
                    jdict[self.KEY_N_SCORE_ABS_STD] = X_features[j][
                        self.KEY_N_SCORE_ABS_STD
                    ]

                    for p, pdict in self.projections[j].items():

                        pdict[self.KEY_P_COUNT_X_GEN] = X_projections[j][p][
                            self.KEY_P_COUNT_X_GEN
                        ]

                        for k, kjpdict in self.class_projections.items():
                            if p in X_class_projections[k][j]:

                                kjpdict[j][p] = {
                                    self.KEY_CP_N_SCORE: X_class_projections[k][j][p][
                                        self.KEY_CP_N_SCORE
                                    ],
                                    self.KEY_CP_N_T: X_class_projections[k][j][p][
                                        self.KEY_CP_N_T
                                    ],
                                    self.KEY_CP_N_I: X_class_projections[k][j][p][
                                        self.KEY_CP_N_I
                                    ],
                                    self.KEY_CP_N_F: X_class_projections[k][j][p][
                                        self.KEY_CP_N_F
                                    ],
                                }

            else:
                # Without downscaling, using 'class_features' and 'class_projections'
                # as subdicts inside 'features' and 'projections' dicts

                for k, kdict in self.classes.items():

                    kdict[self.KEY_N_T_MIN] = float(X_classes[k][self.KEY_N_T_MIN])
                    kdict[self.KEY_N_T_MAX] = float(X_classes[k][self.KEY_N_T_MAX])
                    kdict[self.KEY_N_T_MEAN] = float(X_classes[k][self.KEY_N_T_MEAN])
                    kdict[self.KEY_N_T_STD] = float(X_classes[k][self.KEY_N_T_STD])
                    kdict[self.KEY_N_I_MIN] = float(X_classes[k][self.KEY_N_I_MIN])
                    kdict[self.KEY_N_I_MAX] = float(X_classes[k][self.KEY_N_I_MAX])
                    kdict[self.KEY_N_I_MEAN] = float(X_classes[k][self.KEY_N_I_MEAN])
                    kdict[self.KEY_N_I_STD] = float(X_classes[k][self.KEY_N_I_STD])
                    kdict[self.KEY_N_F_MIN] = float(X_classes[k][self.KEY_N_F_MIN])
                    kdict[self.KEY_N_F_MAX] = float(X_classes[k][self.KEY_N_F_MAX])
                    kdict[self.KEY_N_F_MEAN] = float(X_classes[k][self.KEY_N_F_MEAN])
                    kdict[self.KEY_N_F_STD] = float(X_classes[k][self.KEY_N_F_STD])

                    kdict[self.KEY_N_SCORE_SIG_MIN] = float(
                        X_classes[k][self.KEY_N_SCORE_SIG_MIN]
                    )
                    kdict[self.KEY_N_SCORE_SIG_MAX] = float(
                        X_classes[k][self.KEY_N_SCORE_SIG_MAX]
                    )
                    kdict[self.KEY_N_SCORE_SIG_MEAN] = float(
                        X_classes[k][self.KEY_N_SCORE_SIG_MEAN]
                    )
                    kdict[self.KEY_N_SCORE_SIG_STD] = float(
                        X_classes[k][self.KEY_N_SCORE_SIG_STD]
                    )
                    kdict[self.KEY_N_SCORE_ABS_MIN] = float(
                        X_classes[k][self.KEY_N_SCORE_ABS_MIN]
                    )
                    kdict[self.KEY_N_SCORE_ABS_MAX] = float(
                        X_classes[k][self.KEY_N_SCORE_ABS_MAX]
                    )
                    kdict[self.KEY_N_SCORE_ABS_MEAN] = float(
                        X_classes[k][self.KEY_N_SCORE_ABS_MEAN]
                    )
                    kdict[self.KEY_N_SCORE_ABS_STD] = float(
                        X_classes[k][self.KEY_N_SCORE_ABS_STD]
                    )

                for j, jdict in self.features.items():

                    jdict[self.KEY_N_T_MIN] = float(X_features[j][self.KEY_N_T_MIN])
                    jdict[self.KEY_N_T_MAX] = float(X_features[j][self.KEY_N_T_MAX])
                    jdict[self.KEY_N_T_MEAN] = float(X_features[j][self.KEY_N_T_MEAN])
                    jdict[self.KEY_N_T_STD] = float(X_features[j][self.KEY_N_T_STD])
                    jdict[self.KEY_N_I_MIN] = float(X_features[j][self.KEY_N_I_MIN])
                    jdict[self.KEY_N_I_MAX] = float(X_features[j][self.KEY_N_I_MAX])
                    jdict[self.KEY_N_I_MEAN] = float(X_features[j][self.KEY_N_I_MEAN])
                    jdict[self.KEY_N_I_STD] = float(X_features[j][self.KEY_N_I_STD])
                    jdict[self.KEY_N_F_MIN] = float(X_features[j][self.KEY_N_F_MIN])
                    jdict[self.KEY_N_F_MAX] = float(X_features[j][self.KEY_N_F_MAX])
                    jdict[self.KEY_N_F_MEAN] = float(X_features[j][self.KEY_N_F_MEAN])
                    jdict[self.KEY_N_F_STD] = float(X_features[j][self.KEY_N_F_STD])

                    jdict[self.KEY_N_SCORE_SIG_MIN] = float(
                        X_features[j][self.KEY_N_SCORE_SIG_MIN]
                    )
                    jdict[self.KEY_N_SCORE_SIG_MAX] = float(
                        X_features[j][self.KEY_N_SCORE_SIG_MAX]
                    )
                    jdict[self.KEY_N_SCORE_SIG_MEAN] = float(
                        X_features[j][self.KEY_N_SCORE_SIG_MEAN]
                    )
                    jdict[self.KEY_N_SCORE_SIG_STD] = float(
                        X_features[j][self.KEY_N_SCORE_SIG_STD]
                    )
                    jdict[self.KEY_N_SCORE_ABS_MIN] = float(
                        X_features[j][self.KEY_N_SCORE_ABS_MIN]
                    )
                    jdict[self.KEY_N_SCORE_ABS_MAX] = float(
                        X_features[j][self.KEY_N_SCORE_ABS_MAX]
                    )
                    jdict[self.KEY_N_SCORE_ABS_MEAN] = float(
                        X_features[j][self.KEY_N_SCORE_ABS_MEAN]
                    )
                    jdict[self.KEY_N_SCORE_ABS_STD] = float(
                        X_features[j][self.KEY_N_SCORE_ABS_STD]
                    )

                    for k, kjtifdict in X_class_features[j][self.KEY_F_CF].items():
                        k = int(k)

                        self.class_features[k][j][self.KEY_N_T_MIN] = float(
                            kjtifdict[self.KEY_N_T_MIN]
                        )
                        self.class_features[k][j][self.KEY_N_T_MAX] = float(
                            kjtifdict[self.KEY_N_T_MAX]
                        )
                        self.class_features[k][j][self.KEY_N_T_MEAN] = float(
                            kjtifdict[self.KEY_N_T_MEAN]
                        )
                        self.class_features[k][j][self.KEY_N_T_STD] = float(
                            kjtifdict[self.KEY_N_T_STD]
                        )
                        self.class_features[k][j][self.KEY_N_I_MIN] = float(
                            kjtifdict[self.KEY_N_I_MIN]
                        )
                        self.class_features[k][j][self.KEY_N_I_MAX] = float(
                            kjtifdict[self.KEY_N_I_MAX]
                        )
                        self.class_features[k][j][self.KEY_N_I_MEAN] = float(
                            kjtifdict[self.KEY_N_I_MEAN]
                        )
                        self.class_features[k][j][self.KEY_N_I_STD] = float(
                            kjtifdict[self.KEY_N_I_STD]
                        )
                        self.class_features[k][j][self.KEY_N_F_MIN] = float(
                            kjtifdict[self.KEY_N_F_MIN]
                        )
                        self.class_features[k][j][self.KEY_N_F_MAX] = float(
                            kjtifdict[self.KEY_N_F_MAX]
                        )
                        self.class_features[k][j][self.KEY_N_F_MEAN] = float(
                            kjtifdict[self.KEY_N_F_MEAN]
                        )
                        self.class_features[k][j][self.KEY_N_F_STD] = float(
                            kjtifdict[self.KEY_N_F_STD]
                        )

                        self.class_features[k][j][self.KEY_N_SCORE_SIG_MIN] = float(
                            kjtifdict[self.KEY_N_SCORE_SIG_MIN]
                        )
                        self.class_features[k][j][self.KEY_N_SCORE_SIG_MAX] = float(
                            kjtifdict[self.KEY_N_SCORE_SIG_MAX]
                        )
                        self.class_features[k][j][self.KEY_N_SCORE_SIG_MEAN] = float(
                            kjtifdict[self.KEY_N_SCORE_SIG_MEAN]
                        )
                        self.class_features[k][j][self.KEY_N_SCORE_SIG_STD] = float(
                            kjtifdict[self.KEY_N_SCORE_SIG_STD]
                        )
                        self.class_features[k][j][self.KEY_N_SCORE_ABS_MIN] = float(
                            kjtifdict[self.KEY_N_SCORE_ABS_MIN]
                        )
                        self.class_features[k][j][self.KEY_N_SCORE_ABS_MAX] = float(
                            kjtifdict[self.KEY_N_SCORE_ABS_MAX]
                        )
                        self.class_features[k][j][self.KEY_N_SCORE_ABS_MEAN] = float(
                            kjtifdict[self.KEY_N_SCORE_ABS_MEAN]
                        )
                        self.class_features[k][j][self.KEY_N_SCORE_ABS_STD] = float(
                            kjtifdict[self.KEY_N_SCORE_ABS_STD]
                        )

                    for p, pdict in self.projections[j].items():

                        pdict[self.KEY_P_COUNT_X_GEN] = int(
                            X_projections[j][p][self.KEY_P_COUNT_X_GEN]
                        )

                        for k, kjpdict in X_class_projections[j][p][
                            self.KEY_P_CP
                        ].items():

                            self.class_projections[int(k)][j][p] = {
                                self.KEY_CP_N_SCORE: float(
                                    kjpdict[self.KEY_CP_N_SCORE]
                                ),
                                self.KEY_CP_N_T: float(kjpdict[self.KEY_CP_N_T]),
                                self.KEY_CP_N_I: float(kjpdict[self.KEY_CP_N_I]),
                                self.KEY_CP_N_F: float(kjpdict[self.KEY_CP_N_F]),
                            }

        else:
            # With downscaling

            for k, kdict in self.classes.items():

                kdict[self.KEY_N_T_MIN] = 1.0
                kdict[self.KEY_N_T_MAX] = 0.0
                kdict[self.KEY_N_T_MEAN] = []
                kdict[self.KEY_N_I_MIN] = 1.0
                kdict[self.KEY_N_I_MAX] = 0.0
                kdict[self.KEY_N_I_MEAN] = []
                kdict[self.KEY_N_F_MIN] = 1.0
                kdict[self.KEY_N_F_MAX] = 0.0
                kdict[self.KEY_N_F_MEAN] = []
                kdict[self.KEY_N_SCORE_SIG_MIN] = 1.0
                kdict[self.KEY_N_SCORE_SIG_MAX] = -1.0
                kdict[self.KEY_N_SCORE_SIG_MEAN] = []
                kdict[self.KEY_N_SCORE_ABS_MIN] = 1.0

            for j, jdict in self.features.items():

                jdict[self.KEY_N_T_MIN] = 1.0
                jdict[self.KEY_N_T_MAX] = 0.0
                jdict[self.KEY_N_T_MEAN] = []
                jdict[self.KEY_N_I_MIN] = 1.0
                jdict[self.KEY_N_I_MAX] = 0.0
                jdict[self.KEY_N_I_MEAN] = []
                jdict[self.KEY_N_F_MIN] = 1.0
                jdict[self.KEY_N_F_MAX] = 0.0
                jdict[self.KEY_N_F_MEAN] = []
                jdict[self.KEY_N_SCORE_SIG_MIN] = 1.0
                jdict[self.KEY_N_SCORE_SIG_MAX] = -1.0
                jdict[self.KEY_N_SCORE_SIG_MEAN] = []
                jdict[self.KEY_N_SCORE_ABS_MIN] = 1.0

            self.class_features = {
                k: {
                    j: {
                        self.KEY_N_T_MIN: 1.0,
                        self.KEY_N_T_MAX: 0.0,
                        self.KEY_N_T_MEAN: [],
                        self.KEY_N_I_MIN: 1.0,
                        self.KEY_N_I_MAX: 0.0,
                        self.KEY_N_I_MEAN: [],
                        self.KEY_N_F_MIN: 1.0,
                        self.KEY_N_F_MAX: 0.0,
                        self.KEY_N_F_MEAN: [],
                        self.KEY_N_SCORE_SIG_MIN: 1.0,
                        self.KEY_N_SCORE_SIG_MAX: -1.0,
                        self.KEY_N_SCORE_SIG_MEAN: [],
                        self.KEY_N_SCORE_ABS_MIN: 1.0,
                    }
                    for j in self.features
                }
                for k in self.classes
            }

            if dict_is_standalone:
                # With downscaling, using standalone 'class_features' and 'class_projections' dicts

                for j, jdict in self.features.items():
                    for p, pdict in self.projections[j].items():

                        pdict[self.KEY_P_COUNT_X_GEN] = X_projections[j][p][
                            self.KEY_P_COUNT_X_GEN
                        ]

                        for k, kdict in self.classes.items():
                            if p in X_class_projections[k][j]:

                                self.class_projections[k][j][p] = {
                                    self.KEY_CP_N_SCORE: X_class_projections[k][j][p][
                                        self.KEY_CP_N_SCORE
                                    ],
                                    self.KEY_CP_N_T: X_class_projections[k][j][p][
                                        self.KEY_CP_N_T
                                    ],
                                    self.KEY_CP_N_I: X_class_projections[k][j][p][
                                        self.KEY_CP_N_I
                                    ],
                                    self.KEY_CP_N_F: X_class_projections[k][j][p][
                                        self.KEY_CP_N_F
                                    ],
                                }

                                tif = self.class_projections[k][j][p]

                                if tif[self.KEY_CP_N_T] < kdict[self.KEY_N_T_MIN]:
                                    kdict[self.KEY_N_T_MIN] = tif[self.KEY_CP_N_T]
                                elif tif[self.KEY_CP_N_T] > kdict[self.KEY_N_T_MAX]:
                                    kdict[self.KEY_N_T_MAX] = tif[self.KEY_CP_N_T]

                                kdict[self.KEY_N_T_MEAN].append(tif[self.KEY_CP_N_T])

                                if tif[self.KEY_CP_N_I] < kdict[self.KEY_N_I_MIN]:
                                    kdict[self.KEY_N_I_MIN] = tif[self.KEY_CP_N_I]
                                elif tif[self.KEY_CP_N_I] > kdict[self.KEY_N_I_MAX]:
                                    kdict[self.KEY_N_I_MAX] = tif[self.KEY_CP_N_I]

                                kdict[self.KEY_N_I_MEAN].append(tif[self.KEY_CP_N_I])

                                if tif[self.KEY_CP_N_F] < kdict[self.KEY_N_F_MIN]:
                                    kdict[self.KEY_N_F_MIN] = tif[self.KEY_CP_N_F]
                                elif tif[self.KEY_CP_N_F] > kdict[self.KEY_N_F_MAX]:
                                    kdict[self.KEY_N_F_MAX] = tif[self.KEY_CP_N_F]

                                kdict[self.KEY_N_F_MEAN].append(tif[self.KEY_CP_N_F])

                                if (
                                    tif[self.KEY_CP_N_SCORE]
                                    < kdict[self.KEY_N_SCORE_SIG_MIN]
                                ):
                                    kdict[self.KEY_N_SCORE_SIG_MIN] = tif[
                                        self.KEY_CP_N_SCORE
                                    ]
                                elif (
                                    tif[self.KEY_CP_N_SCORE]
                                    > kdict[self.KEY_N_SCORE_SIG_MAX]
                                ):
                                    kdict[self.KEY_N_SCORE_SIG_MAX] = tif[
                                        self.KEY_CP_N_SCORE
                                    ]

                                kdict[self.KEY_N_SCORE_SIG_MEAN].append(
                                    tif[self.KEY_CP_N_SCORE]
                                )

                                if tif[self.KEY_CP_N_T] < jdict[self.KEY_N_T_MIN]:
                                    jdict[self.KEY_N_T_MIN] = tif[self.KEY_CP_N_T]
                                elif tif[self.KEY_CP_N_T] > jdict[self.KEY_N_T_MAX]:
                                    jdict[self.KEY_N_T_MAX] = tif[self.KEY_CP_N_T]

                                jdict[self.KEY_N_T_MEAN].append(tif[self.KEY_CP_N_T])

                                if tif[self.KEY_CP_N_I] < jdict[self.KEY_N_I_MIN]:
                                    jdict[self.KEY_N_I_MIN] = tif[self.KEY_CP_N_I]
                                elif tif[self.KEY_CP_N_I] > jdict[self.KEY_N_I_MAX]:
                                    jdict[self.KEY_N_I_MAX] = tif[self.KEY_CP_N_I]

                                jdict[self.KEY_N_I_MEAN].append(tif[self.KEY_CP_N_I])

                                if tif[self.KEY_CP_N_F] < jdict[self.KEY_N_F_MIN]:
                                    jdict[self.KEY_N_F_MIN] = tif[self.KEY_CP_N_F]
                                elif tif[self.KEY_CP_N_F] > jdict[self.KEY_N_F_MAX]:
                                    jdict[self.KEY_N_F_MAX] = tif[self.KEY_CP_N_F]

                                jdict[self.KEY_N_F_MEAN].append(tif[self.KEY_CP_N_F])

                                if (
                                    tif[self.KEY_CP_N_SCORE]
                                    < jdict[self.KEY_N_SCORE_SIG_MIN]
                                ):
                                    jdict[self.KEY_N_SCORE_SIG_MIN] = tif[
                                        self.KEY_CP_N_SCORE
                                    ]
                                elif (
                                    tif[self.KEY_CP_N_SCORE]
                                    > jdict[self.KEY_N_SCORE_SIG_MAX]
                                ):
                                    jdict[self.KEY_N_SCORE_SIG_MAX] = tif[
                                        self.KEY_CP_N_SCORE
                                    ]

                                jdict[self.KEY_N_SCORE_SIG_MEAN].append(
                                    tif[self.KEY_CP_N_SCORE]
                                )

                                kjtifdict = self.class_features[k][j]

                                if tif[self.KEY_CP_N_T] < kjtifdict[self.KEY_N_T_MIN]:
                                    kjtifdict[self.KEY_N_T_MIN] = tif[self.KEY_CP_N_T]
                                elif tif[self.KEY_CP_N_T] > kjtifdict[self.KEY_N_T_MAX]:
                                    kjtifdict[self.KEY_N_T_MAX] = tif[self.KEY_CP_N_T]

                                kjtifdict[self.KEY_N_T_MEAN].append(
                                    tif[self.KEY_CP_N_T]
                                )

                                if tif[self.KEY_CP_N_I] < kjtifdict[self.KEY_N_I_MIN]:
                                    kjtifdict[self.KEY_N_I_MIN] = tif[self.KEY_CP_N_I]
                                elif tif[self.KEY_CP_N_I] > kjtifdict[self.KEY_N_I_MAX]:
                                    kjtifdict[self.KEY_N_I_MAX] = tif[self.KEY_CP_N_I]

                                kjtifdict[self.KEY_N_I_MEAN].append(
                                    tif[self.KEY_CP_N_I]
                                )

                                if tif[self.KEY_CP_N_F] < kjtifdict[self.KEY_N_F_MIN]:
                                    kjtifdict[self.KEY_N_F_MIN] = tif[self.KEY_CP_N_F]
                                elif tif[self.KEY_CP_N_F] > kjtifdict[self.KEY_N_F_MAX]:
                                    kjtifdict[self.KEY_N_F_MAX] = tif[self.KEY_CP_N_F]

                                kjtifdict[self.KEY_N_F_MEAN].append(
                                    tif[self.KEY_CP_N_F]
                                )

                                if (
                                    tif[self.KEY_CP_N_SCORE]
                                    < kjtifdict[self.KEY_N_SCORE_SIG_MIN]
                                ):
                                    kjtifdict[self.KEY_N_SCORE_SIG_MIN] = tif[
                                        self.KEY_CP_N_SCORE
                                    ]
                                elif (
                                    tif[self.KEY_CP_N_SCORE]
                                    > kjtifdict[self.KEY_N_SCORE_SIG_MAX]
                                ):
                                    kjtifdict[self.KEY_N_SCORE_SIG_MAX] = tif[
                                        self.KEY_CP_N_SCORE
                                    ]

                                kjtifdict[self.KEY_N_SCORE_SIG_MEAN].append(
                                    tif[self.KEY_CP_N_SCORE]
                                )

                                temp = abs(tif[self.KEY_CP_N_SCORE])

                                if temp < kdict[self.KEY_N_SCORE_ABS_MIN]:
                                    kdict[self.KEY_N_SCORE_ABS_MIN] = temp

                                if temp < jdict[self.KEY_N_SCORE_ABS_MIN]:
                                    jdict[self.KEY_N_SCORE_ABS_MIN] = temp

                                if temp < kjtifdict[self.KEY_N_SCORE_ABS_MIN]:
                                    kjtifdict[self.KEY_N_SCORE_ABS_MIN] = temp

            else:
                # With downscaling, using 'class_features' and 'class_projections'
                # as subdicts inside 'features' and 'projections' dicts

                for j, jdict in self.features.items():
                    for p, pdict in self.projections[j].items():

                        pdict[self.KEY_P_COUNT_X_GEN] = int(
                            X_projections[j][p][self.KEY_P_COUNT_X_GEN]
                        )

                        for k, kjpdict in X_class_projections[j][p][
                            self.KEY_P_CP
                        ].items():
                            k = int(k)

                            self.class_projections[k][j][p] = {
                                self.KEY_CP_N_SCORE: float(
                                    kjpdict[self.KEY_CP_N_SCORE]
                                ),
                                self.KEY_CP_N_T: float(kjpdict[self.KEY_CP_N_T]),
                                self.KEY_CP_N_I: float(kjpdict[self.KEY_CP_N_I]),
                                self.KEY_CP_N_F: float(kjpdict[self.KEY_CP_N_F]),
                            }

                            tif = self.class_projections[k][j][p]

                            kdict = self.classes[k]

                            if tif[self.KEY_CP_N_T] < kdict[self.KEY_N_T_MIN]:
                                kdict[self.KEY_N_T_MIN] = tif[self.KEY_CP_N_T]
                            elif tif[self.KEY_CP_N_T] > kdict[self.KEY_N_T_MAX]:
                                kdict[self.KEY_N_T_MAX] = tif[self.KEY_CP_N_T]

                            kdict[self.KEY_N_T_MEAN].append(tif[self.KEY_CP_N_T])

                            if tif[self.KEY_CP_N_I] < kdict[self.KEY_N_I_MIN]:
                                kdict[self.KEY_N_I_MIN] = tif[self.KEY_CP_N_I]
                            elif tif[self.KEY_CP_N_I] > kdict[self.KEY_N_I_MAX]:
                                kdict[self.KEY_N_I_MAX] = tif[self.KEY_CP_N_I]

                            kdict[self.KEY_N_I_MEAN].append(tif[self.KEY_CP_N_I])

                            if tif[self.KEY_CP_N_F] < kdict[self.KEY_N_F_MIN]:
                                kdict[self.KEY_N_F_MIN] = tif[self.KEY_CP_N_F]
                            elif tif[self.KEY_CP_N_F] > kdict[self.KEY_N_F_MAX]:
                                kdict[self.KEY_N_F_MAX] = tif[self.KEY_CP_N_F]

                            kdict[self.KEY_N_F_MEAN].append(tif[self.KEY_CP_N_F])

                            if (
                                tif[self.KEY_CP_N_SCORE]
                                < kdict[self.KEY_N_SCORE_SIG_MIN]
                            ):
                                kdict[self.KEY_N_SCORE_SIG_MIN] = tif[
                                    self.KEY_CP_N_SCORE
                                ]
                            elif (
                                tif[self.KEY_CP_N_SCORE]
                                > kdict[self.KEY_N_SCORE_SIG_MAX]
                            ):
                                kdict[self.KEY_N_SCORE_SIG_MAX] = tif[
                                    self.KEY_CP_N_SCORE
                                ]

                            kdict[self.KEY_N_SCORE_SIG_MEAN].append(
                                tif[self.KEY_CP_N_SCORE]
                            )

                            if tif[self.KEY_CP_N_T] < jdict[self.KEY_N_T_MIN]:
                                jdict[self.KEY_N_T_MIN] = tif[self.KEY_CP_N_T]
                            elif tif[self.KEY_CP_N_T] > jdict[self.KEY_N_T_MAX]:
                                jdict[self.KEY_N_T_MAX] = tif[self.KEY_CP_N_T]

                            jdict[self.KEY_N_T_MEAN].append(tif[self.KEY_CP_N_T])

                            if tif[self.KEY_CP_N_I] < jdict[self.KEY_N_I_MIN]:
                                jdict[self.KEY_N_I_MIN] = tif[self.KEY_CP_N_I]
                            elif tif[self.KEY_CP_N_I] > jdict[self.KEY_N_I_MAX]:
                                jdict[self.KEY_N_I_MAX] = tif[self.KEY_CP_N_I]

                            jdict[self.KEY_N_I_MEAN].append(tif[self.KEY_CP_N_I])

                            if tif[self.KEY_CP_N_F] < jdict[self.KEY_N_F_MIN]:
                                jdict[self.KEY_N_F_MIN] = tif[self.KEY_CP_N_F]
                            elif tif[self.KEY_CP_N_F] > jdict[self.KEY_N_F_MAX]:
                                jdict[self.KEY_N_F_MAX] = tif[self.KEY_CP_N_F]

                            jdict[self.KEY_N_F_MEAN].append(tif[self.KEY_CP_N_F])

                            if (
                                tif[self.KEY_CP_N_SCORE]
                                < jdict[self.KEY_N_SCORE_SIG_MIN]
                            ):
                                jdict[self.KEY_N_SCORE_SIG_MIN] = tif[
                                    self.KEY_CP_N_SCORE
                                ]
                            elif (
                                tif[self.KEY_CP_N_SCORE]
                                > jdict[self.KEY_N_SCORE_SIG_MAX]
                            ):
                                jdict[self.KEY_N_SCORE_SIG_MAX] = tif[
                                    self.KEY_CP_N_SCORE
                                ]

                            jdict[self.KEY_N_SCORE_SIG_MEAN].append(
                                tif[self.KEY_CP_N_SCORE]
                            )

                            kjtifdict = self.class_features[k][j]

                            if tif[self.KEY_CP_N_T] < kjtifdict[self.KEY_N_T_MIN]:
                                kjtifdict[self.KEY_N_T_MIN] = tif[self.KEY_CP_N_T]
                            elif tif[self.KEY_CP_N_T] > kjtifdict[self.KEY_N_T_MAX]:
                                kjtifdict[self.KEY_N_T_MAX] = tif[self.KEY_CP_N_T]

                            kjtifdict[self.KEY_N_T_MEAN].append(tif[self.KEY_CP_N_T])

                            if tif[self.KEY_CP_N_I] < kjtifdict[self.KEY_N_I_MIN]:
                                kjtifdict[self.KEY_N_I_MIN] = tif[self.KEY_CP_N_I]
                            elif tif[self.KEY_CP_N_I] > kjtifdict[self.KEY_N_I_MAX]:
                                kjtifdict[self.KEY_N_I_MAX] = tif[self.KEY_CP_N_I]

                            kjtifdict[self.KEY_N_I_MEAN].append(tif[self.KEY_CP_N_I])

                            if tif[self.KEY_CP_N_F] < kjtifdict[self.KEY_N_F_MIN]:
                                kjtifdict[self.KEY_N_F_MIN] = tif[self.KEY_CP_N_F]
                            elif tif[self.KEY_CP_N_F] > kjtifdict[self.KEY_N_F_MAX]:
                                kjtifdict[self.KEY_N_F_MAX] = tif[self.KEY_CP_N_F]

                            kjtifdict[self.KEY_N_F_MEAN].append(tif[self.KEY_CP_N_F])

                            if (
                                tif[self.KEY_CP_N_SCORE]
                                < kjtifdict[self.KEY_N_SCORE_SIG_MIN]
                            ):
                                kjtifdict[self.KEY_N_SCORE_SIG_MIN] = tif[
                                    self.KEY_CP_N_SCORE
                                ]
                            elif (
                                tif[self.KEY_CP_N_SCORE]
                                > kjtifdict[self.KEY_N_SCORE_SIG_MAX]
                            ):
                                kjtifdict[self.KEY_N_SCORE_SIG_MAX] = tif[
                                    self.KEY_CP_N_SCORE
                                ]

                            kjtifdict[self.KEY_N_SCORE_SIG_MEAN].append(
                                tif[self.KEY_CP_N_SCORE]
                            )

                            temp = abs(tif[self.KEY_CP_N_SCORE])

                            if temp < kdict[self.KEY_N_SCORE_ABS_MIN]:
                                kdict[self.KEY_N_SCORE_ABS_MIN] = temp

                            if temp < jdict[self.KEY_N_SCORE_ABS_MIN]:
                                jdict[self.KEY_N_SCORE_ABS_MIN] = temp

                            if temp < kjtifdict[self.KEY_N_SCORE_ABS_MIN]:
                                kjtifdict[self.KEY_N_SCORE_ABS_MIN] = temp

            # Downscaled means and stds for classes
            for k, kdict in self.classes.items():

                temp = np.array(kdict[self.KEY_N_T_MEAN])
                kdict[self.KEY_N_T_MEAN] = temp.mean().item()
                kdict[self.KEY_N_T_STD] = np.std(
                    temp, mean=kdict[self.KEY_N_T_MEAN], ddof=0
                ).item()

                temp = np.array(kdict[self.KEY_N_I_MEAN])
                kdict[self.KEY_N_I_MEAN] = temp.mean().item()
                kdict[self.KEY_N_I_STD] = np.std(
                    temp, mean=kdict[self.KEY_N_I_MEAN], ddof=0
                ).item()

                temp = np.array(kdict[self.KEY_N_F_MEAN])
                kdict[self.KEY_N_F_MEAN] = temp.mean().item()
                kdict[self.KEY_N_F_STD] = np.std(
                    temp, mean=kdict[self.KEY_N_F_MEAN], ddof=0
                ).item()

                temp = np.array(kdict[self.KEY_N_SCORE_SIG_MEAN])
                kdict[self.KEY_N_SCORE_SIG_MEAN] = temp.mean().item()
                kdict[self.KEY_N_SCORE_SIG_STD] = np.std(
                    temp, mean=kdict[self.KEY_N_SCORE_SIG_MEAN], ddof=0
                ).item()

                temp = np.abs(temp)
                kdict[self.KEY_N_SCORE_ABS_MEAN] = temp.mean().item()
                kdict[self.KEY_N_SCORE_ABS_STD] = np.std(
                    temp, mean=kdict[self.KEY_N_SCORE_ABS_MEAN], ddof=0
                ).item()

                kdict[self.KEY_N_SCORE_ABS_MAX] = max(
                    abs(kdict[self.KEY_N_SCORE_SIG_MIN]),
                    abs(kdict[self.KEY_N_SCORE_SIG_MAX]),
                )

                # Downscaled means and stds for class features
                for j, kjtifdict in self.class_features[k].items():

                    temp = np.array(kjtifdict[self.KEY_N_T_MEAN])
                    kjtifdict[self.KEY_N_T_MEAN] = temp.mean().item()
                    kjtifdict[self.KEY_N_T_STD] = np.std(
                        temp, mean=kjtifdict[self.KEY_N_T_MEAN], ddof=0
                    ).item()

                    temp = np.array(kjtifdict[self.KEY_N_I_MEAN])
                    kjtifdict[self.KEY_N_I_MEAN] = temp.mean().item()
                    kjtifdict[self.KEY_N_I_STD] = np.std(
                        temp, mean=kjtifdict[self.KEY_N_I_MEAN], ddof=0
                    ).item()

                    temp = np.array(kjtifdict[self.KEY_N_F_MEAN])
                    kjtifdict[self.KEY_N_F_MEAN] = temp.mean().item()
                    kjtifdict[self.KEY_N_F_STD] = np.std(
                        temp, mean=kjtifdict[self.KEY_N_F_MEAN], ddof=0
                    ).item()

                    temp = np.array(kjtifdict[self.KEY_N_SCORE_SIG_MEAN])
                    kjtifdict[self.KEY_N_SCORE_SIG_MEAN] = temp.mean().item()
                    kjtifdict[self.KEY_N_SCORE_SIG_STD] = np.std(
                        temp, mean=kjtifdict[self.KEY_N_SCORE_SIG_MEAN], ddof=0
                    ).item()

                    temp = np.abs(temp)
                    kjtifdict[self.KEY_N_SCORE_ABS_MEAN] = temp.mean().item()
                    kjtifdict[self.KEY_N_SCORE_ABS_STD] = np.std(
                        temp, mean=kjtifdict[self.KEY_N_SCORE_ABS_MEAN], ddof=0
                    ).item()

                    kjtifdict[self.KEY_N_SCORE_ABS_MAX] = max(
                        abs(kjtifdict[self.KEY_N_SCORE_SIG_MIN]),
                        abs(kjtifdict[self.KEY_N_SCORE_SIG_MAX]),
                    )

            # Downscaled means and stds for features
            for j, jdict in self.features.items():

                temp = np.array(jdict[self.KEY_N_T_MEAN])
                jdict[self.KEY_N_T_MEAN] = temp.mean().item()
                jdict[self.KEY_N_T_STD] = np.std(
                    temp, mean=jdict[self.KEY_N_T_MEAN], ddof=0
                ).item()

                temp = np.array(jdict[self.KEY_N_I_MEAN])
                jdict[self.KEY_N_I_MEAN] = temp.mean().item()
                jdict[self.KEY_N_I_STD] = np.std(
                    temp, mean=jdict[self.KEY_N_I_MEAN], ddof=0
                ).item()

                temp = np.array(jdict[self.KEY_N_F_MEAN])
                jdict[self.KEY_N_F_MEAN] = temp.mean().item()
                jdict[self.KEY_N_F_STD] = np.std(
                    temp, mean=jdict[self.KEY_N_F_MEAN], ddof=0
                ).item()

                temp = np.array(jdict[self.KEY_N_SCORE_SIG_MEAN])
                jdict[self.KEY_N_SCORE_SIG_MEAN] = temp.mean().item()
                jdict[self.KEY_N_SCORE_SIG_STD] = np.std(
                    temp, mean=jdict[self.KEY_N_SCORE_SIG_MEAN], ddof=0
                ).item()

                temp = np.abs(temp)
                jdict[self.KEY_N_SCORE_ABS_MEAN] = temp.mean().item()
                jdict[self.KEY_N_SCORE_ABS_STD] = np.std(
                    temp, mean=jdict[self.KEY_N_SCORE_ABS_MEAN], ddof=0
                ).item()

                jdict[self.KEY_N_SCORE_ABS_MAX] = max(
                    abs(jdict[self.KEY_N_SCORE_SIG_MIN]),
                    abs(jdict[self.KEY_N_SCORE_SIG_MAX]),
                )

        # ------------------------------

        self.class_regions = {k: {} for k in self.classes}

        if self._downscaling == 1:
            # Without downscaling

            if dict_is_standalone:
                # Without downscaling, using a standalone 'class_regions' dict

                for r, rdict in self.regions.items():

                    rdict[self.KEY_R_COUNT_X_GEN] = X_regions[r][self.KEY_R_COUNT_X_GEN]

                    for k, krdict in self.class_regions.items():
                        if r in X_class_regions[k]:
                            krdict[r] = {
                                self.KEY_CR_COUNT_X: X_class_regions[k][r][
                                    self.KEY_CR_COUNT_X
                                ],
                                self.KEY_CR_COUNT_X_GEN: X_class_regions[k][r][
                                    self.KEY_CR_COUNT_X_GEN
                                ],
                            }

                for k, kdict in self.classes.items():

                    kdict[self.KEY_C_MIN_R] = X_classes[k][self.KEY_C_MIN_R]
                    kdict[self.KEY_C_MAX_R] = X_classes[k][self.KEY_C_MAX_R]
                    kdict[self.KEY_C_COUNT_R] = X_classes[k][self.KEY_C_COUNT_R]

            else:
                # Without downscaling, using 'class_regions' as subdict inside 'regions' dict

                for r, rdict in self.regions.items():
                    rdict[self.KEY_R_COUNT_X_GEN] = int(
                        X_regions[r][self.KEY_R_COUNT_X_GEN]
                    )

                    for k, krdict in X_class_regions[r][self.KEY_R_CR].items():
                        self.class_regions[int(k)][r] = {
                            self.KEY_CR_COUNT_X: int(krdict[self.KEY_CR_COUNT_X]),
                            self.KEY_CR_COUNT_X_GEN: int(
                                krdict[self.KEY_CR_COUNT_X_GEN]
                            ),
                        }

                for k, kdict in self.classes.items():

                    kdict[self.KEY_C_MIN_R] = tuple(
                        int(p)
                        for p in str(X_classes[k][self.KEY_C_MIN_R])[1:-1].split(",")
                    )
                    kdict[self.KEY_C_MAX_R] = tuple(
                        int(p)
                        for p in str(X_classes[k][self.KEY_C_MAX_R])[1:-1].split(",")
                    )
                    kdict[self.KEY_C_COUNT_R] = int(X_classes[k][self.KEY_C_COUNT_R])

        else:
            # With downscaling

            if dict_is_standalone:
                # With downscaling, using a standalone 'class_regions' dict

                for k, krdict in X_class_regions.items():
                    for r, rdict in krdict.items():

                        rnew = tuple(int(p / self._downscaling) for p in r)

                        if self.KEY_R_COUNT_X_GEN in self.regions[rnew]:
                            self.regions[rnew][self.KEY_R_COUNT_X_GEN] += rdict[
                                self.KEY_R_COUNT_X_GEN
                            ]
                        else:
                            self.regions[rnew][self.KEY_R_COUNT_X_GEN] = rdict[
                                self.KEY_R_COUNT_X_GEN
                            ]

                        if rnew in self.class_regions[k]:
                            self.class_regions[k][rnew][self.KEY_CR_COUNT_X] += rdict[
                                self.KEY_CR_COUNT_X
                            ]
                            self.class_regions[k][rnew][
                                self.KEY_CR_COUNT_X_GEN
                            ] += rdict[self.KEY_CR_COUNT_X_GEN]
                        else:
                            self.class_regions[k][rnew] = {
                                self.KEY_CR_COUNT_X: rdict[self.KEY_CR_COUNT_X],
                                self.KEY_CR_COUNT_X_GEN: rdict[self.KEY_CR_COUNT_X_GEN],
                            }

                for k, kdict in self.classes.items():

                    kdict[self.KEY_C_MIN_R] = tuple(
                        int(p / self._downscaling)
                        for p in X_classes[k][self.KEY_C_MIN_R]
                    )
                    kdict[self.KEY_C_MAX_R] = tuple(
                        int(p / self._downscaling)
                        for p in X_classes[k][self.KEY_C_MAX_R]
                    )
                    kdict[self.KEY_C_COUNT_R] = len(self.class_regions[k])

            else:
                # With downscaling, using 'class_regions' as subdict inside 'regions' dict

                for r, rdict in X_class_regions.items():

                    rnew = tuple(int(p / self._downscaling) for p in r)

                    if self.KEY_R_COUNT_X_GEN in self.regions[rnew]:
                        self.regions[rnew][self.KEY_R_COUNT_X_GEN] += int(
                            rdict[self.KEY_R_COUNT_X_GEN]
                        )
                    else:
                        self.regions[rnew][self.KEY_R_COUNT_X_GEN] = int(
                            rdict[self.KEY_R_COUNT_X_GEN]
                        )

                    for k, krdict in rdict[self.KEY_R_CR].items():
                        k = int(k)

                        if rnew in self.class_regions[k]:
                            self.class_regions[k][rnew][self.KEY_CR_COUNT_X] += int(
                                krdict[self.KEY_CR_COUNT_X]
                            )
                            self.class_regions[k][rnew][self.KEY_CR_COUNT_X_GEN] += int(
                                krdict[self.KEY_CR_COUNT_X_GEN]
                            )
                        else:
                            self.class_regions[k][rnew] = {
                                self.KEY_CR_COUNT_X: int(krdict[self.KEY_CR_COUNT_X]),
                                self.KEY_CR_COUNT_X_GEN: int(
                                    krdict[self.KEY_CR_COUNT_X_GEN]
                                ),
                            }

                for k, kdict in self.classes.items():

                    kdict[self.KEY_C_MIN_R] = tuple(
                        int(int(p) / self._downscaling)
                        for p in str(X_classes[k][self.KEY_C_MIN_R])[1:-1].split(",")
                    )
                    kdict[self.KEY_C_MAX_R] = tuple(
                        int(int(p) / self._downscaling)
                        for p in str(X_classes[k][self.KEY_C_MAX_R])[1:-1].split(",")
                    )
                    kdict[self.KEY_C_COUNT_R] = len(self.class_regions[k])

    # ------------------------------

    def __init_from_input(
        self,
        base_regions,
        model,
        quantity,
        cnames,
        y_is_classification,
    ):

        if not callable(model):
            raise ValueError(
                "The 'model_fn' argument must be a callable function"
                + " that returns predictions for a 2D array-like of data instances"
            )

        Xbase = self.generate(
            base_regions, quantity=quantity, realistic=False, return_list=True
        )

        try:
            ybase = model(Xbase)
        except Exception as e:
            raise ValueError(
                "The 'model_fn' function had an error when called"
                + " with a 2D array-like of the base data instances"
            ) from e

        try:
            ybase = np.array(ybase, copy=None, ndmin=1)
        except Exception as e:
            raise TypeError(
                "The 'model_fn' function must return a 1D array-like of predictions in the (n_rows, ) shape"
            ) from e

        if len(ybase.shape) != 1 or ybase.shape[0] != len(Xbase):
            raise TypeError(
                "The 'model_fn' function must return a 1D array-like of predictions in the (n_rows, ) shape,"
                + " where n_rows matches the input 2D array-like"
            )

        # ------------------------------

        gen_regions = self.permutate(return_list=True, return_by_tuple=True)

        Xgen = self.generate(
            gen_regions, quantity=quantity, realistic=False, return_list=True
        )

        if len(Xgen) != len(gen_regions) * quantity:
            raise ValueError(
                "The 'model_gen_quantity' argument has a value that is not supported yet"
            )

        try:
            ygen = model(Xgen)
        except Exception as e:
            raise ValueError(
                "The 'model_fn' function had an error when called"
                + " with a 2D array-like of generated data instances"
            ) from e

        try:
            ygen = np.array(ygen, copy=None, ndmin=1)
        except Exception as e:
            raise TypeError(
                "The 'model_fn' function must return a 1D array-like of predictions in the (n_rows, ) shape"
            ) from e

        if len(ygen.shape) != 1 or ygen.shape[0] != len(Xgen):
            raise TypeError(
                "The 'model_fn' function must return a 1D array-like of predictions in the (n_rows, ) shape,"
                + " where n_rows matches the input 2D array-like"
            )

        # ------------------------------

        if y_is_classification:
            # For classification tasks
            try:
                ynames, ybase, ycounts = np.unique(
                    ybase, return_inverse=True, return_counts=True, sorted=True
                )
            except Exception as e:
                raise TypeError(
                    "The 'model_fn' function must return a 1D array-like of predictions in the (n_rows, ) shape"
                ) from e

            ybase = ybase.astype(int)

            try:
                ygennames, ygen, ygencounts = np.unique(
                    ygen, return_inverse=True, return_counts=True, sorted=True
                )
            except Exception as e:
                raise TypeError(
                    "The 'model_fn' function must return a 1D array-like of predictions in the (n_rows, ) shape"
                ) from e

            ygen = ygen.astype(int)

            if cnames is None:
                # With y, using its values as class names
                try:
                    cnames = [str(item.item()) for item in ynames]
                except Exception as e:
                    raise TypeError(
                        "The 'model_fn' function must return adequate predictions or class names"
                    ) from e

                try:
                    cgennames = [str(item.item()) for item in ygennames]
                except Exception as e:
                    raise TypeError(
                        "The 'model_fn' function must return adequate predictions or class names"
                    ) from e

                if cnames != cgennames:
                    raise ValueError(
                        "The 'model_fn' function assigned the generated data instances"
                        + " to different labels than the original data instances"
                        + " . This is not supported yet"
                    )

            else:
                # With y, using provided class names
                if len(cnames) != len(ynames):
                    raise ValueError(
                        "The 'cnames' argument must be an array-like"
                        + " of class names in the (n_classes, ) shape,"
                        + " where n_classes matches the 'model_fn' function"
                    )

                if len(ynames) != len(ygennames):
                    raise ValueError(
                        "The 'model_fn' function assigned the generated data instances"
                        + " to different labels than the original data instances"
                        + " . This is not supported yet"
                    )

            self.classes = {
                k: {
                    self.KEY_C_NAME: cname[: self.CONFIG_C_NAME_LENGTH],
                    self.KEY_C_INIT: self.VAL_C_INIT_CONFIGURED,
                    self.KEY_C_COUNT_X: ycounts[k].item(),
                    self.KEY_C_COUNT_X_GEN: ygencounts[k].item(),
                }
                for k, cname in enumerate(cnames)
            }

        else:
            # For regression tasks
            ydict = {}

            try:
                minmin = ybase.min().item()

                ybase = analyze_recursive(
                    np.zeros(ybase.shape, dtype=self.info[self.KEY_I_STORE_DTYPE]),
                    ybase,
                    ydict,
                    minmin,
                    minmin,
                    ybase.max().item(),
                    self.CONFIG_Y_INFERRED_GRANULARITY_DEFAULT,
                    0,
                )
            except Exception as e:
                raise TypeError(
                    "The 'model_fn' function must predict continuous values when 'classification'=False"
                ) from e

            try:
                ygen = self.__convert_recursive(
                    np.zeros(ygen.shape, dtype=self.info[self.KEY_I_STORE_DTYPE]),
                    ygen,
                    ydict,
                    self.CONFIG_Y_INFERRED_GRANULARITY_DEFAULT,
                    0,
                )
            except Exception as e:
                raise TypeError(
                    "The 'model_fn' function must predict continuous values when 'classification'=False"
                ) from e

            ygennames, ygencounts = np.unique(ygen, return_counts=True, sorted=True)

            self.classes = {
                k: {
                    self.KEY_C_NAME: f"{self.CONFIG_C_NAME_DEFAULT}{str(k)}"[
                        : self.CONFIG_C_NAME_LENGTH
                    ]
                    + f" [{str(kdict[self.KEY_P_BIN_MIN])}, {str(kdict[self.KEY_P_BIN_MAX])}]",
                    self.KEY_C_INIT: self.VAL_C_INIT_INFERRED,
                    self.KEY_C_COUNT_X: kdict[self.KEY_P_COUNT_X],
                    self.KEY_C_COUNT_X_GEN: ygencounts[
                        np.searchsorted(ygennames, k)
                    ].item(),
                }
                for k, kdict in ydict.items()
            }

        self.info[self.KEY_I_COUNT_C] = len(self.classes)
        self.info[self.KEY_I_COUNT_X_GEN] = ygen.shape[0]

        # ------------------------------

        for k, kdict in self.classes.items():
            kdict[self.KEY_C_MIN_R] = self._max_region
            kdict[self.KEY_C_MAX_R] = self._min_region

            kdict[self.KEY_N_T_MIN] = 1.0
            kdict[self.KEY_N_T_MAX] = 0.0
            kdict[self.KEY_N_T_MEAN] = []
            kdict[self.KEY_N_I_MIN] = 1.0
            kdict[self.KEY_N_I_MAX] = 0.0
            kdict[self.KEY_N_I_MEAN] = []
            kdict[self.KEY_N_F_MIN] = 1.0
            kdict[self.KEY_N_F_MAX] = 0.0
            kdict[self.KEY_N_F_MEAN] = []
            kdict[self.KEY_N_SCORE_SIG_MIN] = 1.0
            kdict[self.KEY_N_SCORE_SIG_MAX] = -1.0
            kdict[self.KEY_N_SCORE_SIG_MEAN] = []
            kdict[self.KEY_N_SCORE_ABS_MIN] = 1.0

        for j, jdict in self.features.items():

            jdict[self.KEY_N_T_MIN] = 1.0
            jdict[self.KEY_N_T_MAX] = 0.0
            jdict[self.KEY_N_T_MEAN] = []
            jdict[self.KEY_N_I_MIN] = 1.0
            jdict[self.KEY_N_I_MAX] = 0.0
            jdict[self.KEY_N_I_MEAN] = []
            jdict[self.KEY_N_F_MIN] = 1.0
            jdict[self.KEY_N_F_MAX] = 0.0
            jdict[self.KEY_N_F_MEAN] = []
            jdict[self.KEY_N_SCORE_SIG_MIN] = 1.0
            jdict[self.KEY_N_SCORE_SIG_MAX] = -1.0
            jdict[self.KEY_N_SCORE_SIG_MEAN] = []
            jdict[self.KEY_N_SCORE_ABS_MIN] = 1.0

        # ------------------------------

        self.class_features = {
            k: {
                j: {
                    self.KEY_N_T_MIN: 1.0,
                    self.KEY_N_T_MAX: 0.0,
                    self.KEY_N_T_MEAN: [],
                    self.KEY_N_I_MIN: 1.0,
                    self.KEY_N_I_MAX: 0.0,
                    self.KEY_N_I_MEAN: [],
                    self.KEY_N_F_MIN: 1.0,
                    self.KEY_N_F_MAX: 0.0,
                    self.KEY_N_F_MEAN: [],
                    self.KEY_N_SCORE_SIG_MIN: 1.0,
                    self.KEY_N_SCORE_SIG_MAX: -1.0,
                    self.KEY_N_SCORE_SIG_MEAN: [],
                    self.KEY_N_SCORE_ABS_MIN: 1.0,
                }
                for j in self.features
            }
            for k in self.classes
        }

        # ------------------------------

        self.class_regions = {k: {} for k in self.classes}

        for i, r in enumerate(base_regions):
            k = ybase[i]

            if r in self.class_regions[k]:
                self.class_regions[k][r][self.KEY_CR_COUNT_X] += 1
            else:
                self.class_regions[k][r] = {
                    self.KEY_CR_COUNT_X: 1,
                    self.KEY_CR_COUNT_X_GEN: 0,
                }

        # ------------------------------

        for i, r in enumerate(gen_regions):

            if r in self.regions:
                self.regions[r][self.KEY_R_COUNT_X_GEN] = quantity
            else:
                self.regions[r] = {
                    self.KEY_R_COUNT_X: 0,
                    self.KEY_R_COUNT_X_GEN: quantity,
                }

            for j, p in enumerate(r):
                self.projections[j][p][self.KEY_P_COUNT_R] += 1

                # if self.KEY_P_COUNT_X_GEN in self.projections[j][p]:
                #     self.projections[j][p][self.KEY_P_COUNT_X_GEN] += quantity
                # else:
                #     self.projections[j][p][self.KEY_P_COUNT_X_GEN] = quantity

                if self.KEY_P_COUNT_X_GEN in self.projections[j][p]:
                    while p != 0:
                        self.projections[j][p][self.KEY_P_COUNT_X_GEN] += quantity
                        p = p // 10

                else:
                    while p != 0:
                        if self.KEY_P_COUNT_X_GEN in self.projections[j][p]:
                            self.projections[j][p][self.KEY_P_COUNT_X_GEN] += quantity
                        else:
                            self.projections[j][p][self.KEY_P_COUNT_X_GEN] = quantity
                        p = p // 10

            for k in ygen[i : i + quantity]:

                if r in self.class_regions[k]:
                    self.class_regions[k][r][self.KEY_CR_COUNT_X_GEN] += 1
                else:
                    self.class_regions[k][r] = {
                        self.KEY_CR_COUNT_X: 0,
                        self.KEY_CR_COUNT_X_GEN: 1,
                    }

        # ------------------------------

        for k, kdict in self.classes.items():
            kdict[self.KEY_C_COUNT_R] = len(self.class_regions[k])

        self.info[self.KEY_I_COUNT_R] += len(gen_regions)

        # ------------------------------

        self.class_projections = {
            k: {j: {} for j in self.features} for k in self.classes
        }

        for k, kdict in self.classes.items():
            kjpdict = self.class_projections[k]

            for r in self.class_regions[k]:
                for j, p in enumerate(r):

                    # Temporary value stored in T, to be safely used for I and F: (p int k)
                    if p in kjpdict[j]:
                        while p != 0:
                            kjpdict[j][p][self.KEY_CP_N_T] += 1
                            p = p // 10

                    else:
                        while p != 0:
                            if p in kjpdict[j]:
                                kjpdict[j][p][self.KEY_CP_N_T] += 1
                            else:
                                kjpdict[j][p] = {self.KEY_CP_N_T: 1}
                            p = p // 10

            # ------------------------------

            for j, jdict in self.features.items():
                kjtifdict = self.class_features[k][j]

                for p, pdict in kjpdict[j].items():

                    # I = Indeterminacy = (Np int k') / Np
                    # Calculated via: (Np - (Np int k)) / Np
                    pdict[self.KEY_CP_N_I] = 0.0
                    divisor = 0

                    for temp in (
                        p - 2 if p % 10 == self.BIN_1 else p - 1,
                        p + 2 if p % 10 == self.BIN_9 else p + 1,
                    ):
                        if temp in self.projections[j]:
                            pdict[self.KEY_CP_N_I] += self.projections[j][temp][
                                self.KEY_P_COUNT_R
                            ]
                            divisor += self.projections[j][temp][self.KEY_P_COUNT_R]

                            if temp in kjpdict[j]:
                                pdict[self.KEY_CP_N_I] -= kjpdict[j][temp][
                                    self.KEY_CP_N_T
                                ]

                    if divisor != 0:
                        pdict[self.KEY_CP_N_I] /= divisor

                    if pdict[self.KEY_CP_N_I] < kdict[self.KEY_N_I_MIN]:
                        kdict[self.KEY_N_I_MIN] = pdict[self.KEY_CP_N_I]

                    elif pdict[self.KEY_CP_N_I] > kdict[self.KEY_N_I_MAX]:
                        kdict[self.KEY_N_I_MAX] = pdict[self.KEY_CP_N_I]

                    kdict[self.KEY_N_I_MEAN].append(pdict[self.KEY_CP_N_I])

                    if pdict[self.KEY_CP_N_I] < jdict[self.KEY_N_I_MIN]:
                        jdict[self.KEY_N_I_MIN] = pdict[self.KEY_CP_N_I]

                    elif pdict[self.KEY_CP_N_I] > jdict[self.KEY_N_I_MAX]:
                        jdict[self.KEY_N_I_MAX] = pdict[self.KEY_CP_N_I]

                    jdict[self.KEY_N_I_MEAN].append(pdict[self.KEY_CP_N_I])

                    if pdict[self.KEY_CP_N_I] < kjtifdict[self.KEY_N_I_MIN]:
                        kjtifdict[self.KEY_N_I_MIN] = pdict[self.KEY_CP_N_I]

                    elif pdict[self.KEY_CP_N_I] > kjtifdict[self.KEY_N_I_MAX]:
                        kjtifdict[self.KEY_N_I_MAX] = pdict[self.KEY_CP_N_I]

                    kjtifdict[self.KEY_N_I_MEAN].append(pdict[self.KEY_CP_N_I])

                    # F = Falsity = (p int k') / k'
                    # Calculated via: (p - (p int k)) / (total - k)
                    pdict[self.KEY_CP_N_F] = (
                        self.projections[j][p][self.KEY_P_COUNT_R]
                        - pdict[self.KEY_CP_N_T]
                    )
                    divisor = self.info[self.KEY_I_COUNT_R] - kdict[self.KEY_C_COUNT_R]

                    if divisor != 0:
                        pdict[self.KEY_CP_N_F] /= divisor

                    if pdict[self.KEY_CP_N_F] < kdict[self.KEY_N_F_MIN]:
                        kdict[self.KEY_N_F_MIN] = pdict[self.KEY_CP_N_F]

                    elif pdict[self.KEY_CP_N_F] > kdict[self.KEY_N_F_MAX]:
                        kdict[self.KEY_N_F_MAX] = pdict[self.KEY_CP_N_F]

                    kdict[self.KEY_N_F_MEAN].append(pdict[self.KEY_CP_N_F])

                    if pdict[self.KEY_CP_N_F] < jdict[self.KEY_N_F_MIN]:
                        jdict[self.KEY_N_F_MIN] = pdict[self.KEY_CP_N_F]

                    elif pdict[self.KEY_CP_N_F] > jdict[self.KEY_N_F_MAX]:
                        jdict[self.KEY_N_F_MAX] = pdict[self.KEY_CP_N_F]

                    jdict[self.KEY_N_F_MEAN].append(pdict[self.KEY_CP_N_F])

                    if pdict[self.KEY_CP_N_F] < kjtifdict[self.KEY_N_F_MIN]:
                        kjtifdict[self.KEY_N_F_MIN] = pdict[self.KEY_CP_N_F]

                    elif pdict[self.KEY_CP_N_F] > kjtifdict[self.KEY_N_F_MAX]:
                        kjtifdict[self.KEY_N_F_MAX] = pdict[self.KEY_CP_N_F]

                    kjtifdict[self.KEY_N_F_MEAN].append(pdict[self.KEY_CP_N_F])

            # ------------------------------

            for j, jdict in self.features.items():
                kjtifdict = self.class_features[k][j]

                for p, pdict in kjpdict[j].items():

                    # T = Truth = (p int k) / p
                    # Only calculated after temporary value was safely used for I and F
                    pdict[self.KEY_CP_N_T] /= self.projections[j][p][self.KEY_P_COUNT_R]

                    if pdict[self.KEY_CP_N_T] < kdict[self.KEY_N_T_MIN]:
                        kdict[self.KEY_N_T_MIN] = pdict[self.KEY_CP_N_T]

                    elif pdict[self.KEY_CP_N_T] > kdict[self.KEY_N_T_MAX]:
                        kdict[self.KEY_N_T_MAX] = pdict[self.KEY_CP_N_T]

                    kdict[self.KEY_N_T_MEAN].append(pdict[self.KEY_CP_N_T])

                    if pdict[self.KEY_CP_N_T] < jdict[self.KEY_N_T_MIN]:
                        jdict[self.KEY_N_T_MIN] = pdict[self.KEY_CP_N_T]

                    elif pdict[self.KEY_CP_N_T] > jdict[self.KEY_N_T_MAX]:
                        jdict[self.KEY_N_T_MAX] = pdict[self.KEY_CP_N_T]

                    jdict[self.KEY_N_T_MEAN].append(pdict[self.KEY_CP_N_T])

                    if pdict[self.KEY_CP_N_T] < kjtifdict[self.KEY_N_T_MIN]:
                        kjtifdict[self.KEY_N_T_MIN] = pdict[self.KEY_CP_N_T]

                    elif pdict[self.KEY_CP_N_T] > kjtifdict[self.KEY_N_T_MAX]:
                        kjtifdict[self.KEY_N_T_MAX] = pdict[self.KEY_CP_N_T]

                    kjtifdict[self.KEY_N_T_MEAN].append(pdict[self.KEY_CP_N_T])

                    # Final Score = (T - F) * (1 - I)
                    pdict[self.KEY_CP_N_SCORE] = (
                        pdict[self.KEY_CP_N_T] - pdict[self.KEY_CP_N_F]
                    ) * (1 - pdict[self.KEY_CP_N_I])

                    if pdict[self.KEY_CP_N_SCORE] < kdict[self.KEY_N_SCORE_SIG_MIN]:
                        kdict[self.KEY_N_SCORE_SIG_MIN] = pdict[self.KEY_CP_N_SCORE]

                    elif pdict[self.KEY_CP_N_SCORE] > kdict[self.KEY_N_SCORE_SIG_MAX]:
                        kdict[self.KEY_N_SCORE_SIG_MAX] = pdict[self.KEY_CP_N_SCORE]

                    kdict[self.KEY_N_SCORE_SIG_MEAN].append(pdict[self.KEY_CP_N_SCORE])

                    if pdict[self.KEY_CP_N_SCORE] < jdict[self.KEY_N_SCORE_SIG_MIN]:
                        jdict[self.KEY_N_SCORE_SIG_MIN] = pdict[self.KEY_CP_N_SCORE]

                    elif pdict[self.KEY_CP_N_SCORE] > jdict[self.KEY_N_SCORE_SIG_MAX]:
                        jdict[self.KEY_N_SCORE_SIG_MAX] = pdict[self.KEY_CP_N_SCORE]

                    jdict[self.KEY_N_SCORE_SIG_MEAN].append(pdict[self.KEY_CP_N_SCORE])

                    if pdict[self.KEY_CP_N_SCORE] < kjtifdict[self.KEY_N_SCORE_SIG_MIN]:
                        kjtifdict[self.KEY_N_SCORE_SIG_MIN] = pdict[self.KEY_CP_N_SCORE]

                    elif (
                        pdict[self.KEY_CP_N_SCORE] > kjtifdict[self.KEY_N_SCORE_SIG_MAX]
                    ):
                        kjtifdict[self.KEY_N_SCORE_SIG_MAX] = pdict[self.KEY_CP_N_SCORE]

                    kjtifdict[self.KEY_N_SCORE_SIG_MEAN].append(
                        pdict[self.KEY_CP_N_SCORE]
                    )

                    temp = abs(pdict[self.KEY_CP_N_SCORE])

                    if temp < kdict[self.KEY_N_SCORE_ABS_MIN]:
                        kdict[self.KEY_N_SCORE_ABS_MIN] = temp

                    if temp < jdict[self.KEY_N_SCORE_ABS_MIN]:
                        jdict[self.KEY_N_SCORE_ABS_MIN] = temp

                    if temp < kjtifdict[self.KEY_N_SCORE_ABS_MIN]:
                        kjtifdict[self.KEY_N_SCORE_ABS_MIN] = temp

        # ------------------------------

        # Calculation of means and stds for classes
        for k, kdict in self.classes.items():

            temp = np.array(kdict[self.KEY_N_T_MEAN])
            kdict[self.KEY_N_T_MEAN] = temp.mean().item()
            kdict[self.KEY_N_T_STD] = np.std(
                temp, mean=kdict[self.KEY_N_T_MEAN], ddof=0
            ).item()

            temp = np.array(kdict[self.KEY_N_I_MEAN])
            kdict[self.KEY_N_I_MEAN] = temp.mean().item()
            kdict[self.KEY_N_I_STD] = np.std(
                temp, mean=kdict[self.KEY_N_I_MEAN], ddof=0
            ).item()

            temp = np.array(kdict[self.KEY_N_F_MEAN])
            kdict[self.KEY_N_F_MEAN] = temp.mean().item()
            kdict[self.KEY_N_F_STD] = np.std(
                temp, mean=kdict[self.KEY_N_F_MEAN], ddof=0
            ).item()

            temp = np.array(kdict[self.KEY_N_SCORE_SIG_MEAN])
            kdict[self.KEY_N_SCORE_SIG_MEAN] = temp.mean().item()
            kdict[self.KEY_N_SCORE_SIG_STD] = np.std(
                temp, mean=kdict[self.KEY_N_SCORE_SIG_MEAN], ddof=0
            ).item()

            temp = np.abs(temp)
            kdict[self.KEY_N_SCORE_ABS_MEAN] = temp.mean().item()
            kdict[self.KEY_N_SCORE_ABS_STD] = np.std(
                temp, mean=kdict[self.KEY_N_SCORE_ABS_MEAN], ddof=0
            ).item()

            kdict[self.KEY_N_SCORE_ABS_MAX] = max(
                abs(kdict[self.KEY_N_SCORE_SIG_MIN]),
                abs(kdict[self.KEY_N_SCORE_SIG_MAX]),
            )

            # Calculation of means and stds for class features
            for j, kjtifdict in self.class_features[k].items():

                temp = np.array(kjtifdict[self.KEY_N_T_MEAN])
                kjtifdict[self.KEY_N_T_MEAN] = temp.mean().item()
                kjtifdict[self.KEY_N_T_STD] = np.std(
                    temp, mean=kjtifdict[self.KEY_N_T_MEAN], ddof=0
                ).item()

                temp = np.array(kjtifdict[self.KEY_N_I_MEAN])
                kjtifdict[self.KEY_N_I_MEAN] = temp.mean().item()
                kjtifdict[self.KEY_N_I_STD] = np.std(
                    temp, mean=kjtifdict[self.KEY_N_I_MEAN], ddof=0
                ).item()

                temp = np.array(kjtifdict[self.KEY_N_F_MEAN])
                kjtifdict[self.KEY_N_F_MEAN] = temp.mean().item()
                kjtifdict[self.KEY_N_F_STD] = np.std(
                    temp, mean=kjtifdict[self.KEY_N_F_MEAN], ddof=0
                ).item()

                temp = np.array(kjtifdict[self.KEY_N_SCORE_SIG_MEAN])
                kjtifdict[self.KEY_N_SCORE_SIG_MEAN] = temp.mean().item()
                kjtifdict[self.KEY_N_SCORE_SIG_STD] = np.std(
                    temp, mean=kjtifdict[self.KEY_N_SCORE_SIG_MEAN], ddof=0
                ).item()

                temp = np.abs(temp)
                kjtifdict[self.KEY_N_SCORE_ABS_MEAN] = temp.mean().item()
                kjtifdict[self.KEY_N_SCORE_ABS_STD] = np.std(
                    temp, mean=kjtifdict[self.KEY_N_SCORE_ABS_MEAN], ddof=0
                ).item()

                kjtifdict[self.KEY_N_SCORE_ABS_MAX] = max(
                    abs(kjtifdict[self.KEY_N_SCORE_SIG_MIN]),
                    abs(kjtifdict[self.KEY_N_SCORE_SIG_MAX]),
                )

        # Calculation of means and stds for features
        for j, jdict in self.features.items():

            temp = np.array(jdict[self.KEY_N_T_MEAN])
            jdict[self.KEY_N_T_MEAN] = temp.mean().item()
            jdict[self.KEY_N_T_STD] = np.std(
                temp, mean=jdict[self.KEY_N_T_MEAN], ddof=0
            ).item()

            temp = np.array(jdict[self.KEY_N_I_MEAN])
            jdict[self.KEY_N_I_MEAN] = temp.mean().item()
            jdict[self.KEY_N_I_STD] = np.std(
                temp, mean=jdict[self.KEY_N_I_MEAN], ddof=0
            ).item()

            temp = np.array(jdict[self.KEY_N_F_MEAN])
            jdict[self.KEY_N_F_MEAN] = temp.mean().item()
            jdict[self.KEY_N_F_STD] = np.std(
                temp, mean=jdict[self.KEY_N_F_MEAN], ddof=0
            ).item()

            temp = np.array(jdict[self.KEY_N_SCORE_SIG_MEAN])
            jdict[self.KEY_N_SCORE_SIG_MEAN] = temp.mean().item()
            jdict[self.KEY_N_SCORE_SIG_STD] = np.std(
                temp, mean=jdict[self.KEY_N_SCORE_SIG_MEAN], ddof=0
            ).item()

            temp = np.abs(temp)
            jdict[self.KEY_N_SCORE_ABS_MEAN] = temp.mean().item()
            jdict[self.KEY_N_SCORE_ABS_STD] = np.std(
                temp, mean=jdict[self.KEY_N_SCORE_ABS_MEAN], ddof=0
            ).item()

            jdict[self.KEY_N_SCORE_ABS_MAX] = max(
                abs(jdict[self.KEY_N_SCORE_SIG_MIN]),
                abs(jdict[self.KEY_N_SCORE_SIG_MAX]),
            )


# ------------------------------
