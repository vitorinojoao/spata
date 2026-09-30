"""spata.model.model_card"""

import json
import numpy as np
from spata.base.card import Card


class ModelCard(Card):
    """ModelCard"""

    CONFIG_Y_INFERRED_GRANULARITY_DEFAULT = 1
    CONFIG_Y_QUANTITY_DEFAULT = 9

    CONFIG_C_NAME_DEFAULT = "Class "
    CONFIG_C_NAME_LENGTH = 20

    # ------------------------------

    KEY_I_COUNT_C = "n_classes"
    KEY_I_COUNT_X_GEN = "n_generated"

    KEY_F_TIF_T_MIN = "truth_min"
    KEY_F_TIF_T_MAX = "truth_max"
    KEY_F_TIF_I_MIN = "indeterminacy_min"
    KEY_F_TIF_I_MAX = "indeterminacy_max"
    KEY_F_TIF_F_MIN = "falsity_min"
    KEY_F_TIF_F_MAX = "falsity_max"

    KEY_P_COUNT_X_GEN = "n_generated"

    KEY_R_COUNT_X_GEN = "n_generated"

    KEY_C_INIT = "init"
    KEY_C_NAME = "name"
    KEY_C_TIF_T_MIN = "truth_min"
    KEY_C_TIF_T_MAX = "truth_max"
    KEY_C_TIF_I_MIN = "indeterminacy_min"
    KEY_C_TIF_I_MAX = "indeterminacy_max"
    KEY_C_TIF_F_MIN = "falsity_min"
    KEY_C_TIF_F_MAX = "falsity_max"
    KEY_C_COUNT_X = "n_inverses"
    KEY_C_COUNT_R = "n_regions"
    KEY_C_MIN_R = "region_min"
    KEY_C_MAX_R = "region_max"
    KEY_C_COUNT_X_GEN = "n_generated"

    KEY_P_CP = "class_projections"
    KEY_CP_TIF_T = "truth"
    KEY_CP_TIF_I = "indeterminacy"
    KEY_CP_TIF_F = "falsity"

    KEY_R_CR = "class_regions"
    KEY_CR_COUNT_X = "n_inverses"
    KEY_CR_COUNT_X_GEN = "n_generated"

    # ------------------------------

    VAL_C_INIT_CONFIGURED = "configured"
    VAL_C_INIT_INFERRED = "inferred"

    VALS_C_INIT = (
        VAL_C_INIT_CONFIGURED,
        VAL_C_INIT_INFERRED,
    )

    # ------------------------------

    def __init__(
        self,
        X,
        model=None,
        cnames=None,
        classification=None,
        quantity=None,
        **kwargs,
    ):
        if cnames is not None:
            try:
                cnames = [str(item) for item in cnames]
            except Exception as e:
                raise TypeError(
                    "The 'cnames' argument must be an array-like of feature names"
                ) from e

        if classification is None:
            is_classification = True

        else:
            try:
                is_classification = bool(classification)
            except Exception as e:
                raise TypeError(
                    "The 'classification' argument must be a boolean"
                ) from e

        if quantity is None:
            quantity = self.CONFIG_Y_QUANTITY_DEFAULT

        else:
            try:
                quantity = int(quantity)
            except Exception as e:
                raise TypeError(
                    "The 'quantity' argument must be an integer value"
                ) from e

            if quantity < 1:
                raise ValueError("The 'quantity' argument must be 1 or higher")

        # ------------------------------

        # Enforce 'keep_base'=True so that 'self.base' is available
        kwargs["keep_base"] = True
        super().__init__(X, **kwargs)

        # ------------------------------

        if isinstance(X, ModelCard):
            self.__init_from_dict(
                X.info,
                X.features,
                X.classes,
                X.projections,
                X.class_projections,
                X.regions,
                X.class_regions,
                cnames,
                True,
            )

        elif (
            isinstance(X, dict)
            and "type" in X
            and X["type"] == "spata"
            and "subtype" in X
            and X["subtype"] == "modelcard"
        ):
            try:
                X_classes = {int(k): kdict for k, kdict in X["classes"].items()}
            except Exception as e:
                raise ValueError(
                    "The 'classes' attribute must contain integer-only class indices"
                ) from e

            self.__init_from_dict(
                self.base["info"],
                self.base["features"],
                X_classes,
                self.base["projections"],
                self.base["projections"],
                self.base["regions"],
                self.base["regions"],
                cnames,
                False,
            )

        else:
            self.__init_from_input(
                self.base, model, cnames, is_classification, quantity
            )

        # ------------------------------

        # Ensure that 'self.base' is always removed in final Model Card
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

    def subhexdigest(self):
        if not hasattr(self, "__subhexdigest"):
            from hashlib import sha3_256

            str_class_regions = {
                k: {str(r): rdict for r, rdict in krdict.items()}
                for k, krdict in self.class_regions.items()
            }

            obj = sha3_256()
            obj.update(
                json.dumps(self.class_projections, sort_keys=True).encode("utf-8")
            )
            obj.update(json.dumps(str_class_regions, sort_keys=True).encode("utf-8"))

            self.__subhexdigest = obj.hexdigest()

        return self.__subhexdigest

    def save(self, filepath=None):
        res = super().save(filepath=None)

        res["subtype"] = "modelcard"
        res["subhexdigest"] = self.subhexdigest()

        res["info"][self.KEY_I_COUNT_C] = self.info[self.KEY_I_COUNT_C]
        res["info"][self.KEY_I_COUNT_X_GEN] = self.info[self.KEY_I_COUNT_X_GEN]

        for j, jdict in self.features.items():
            res["features"][j][self.KEY_F_TIF_T_MIN] = jdict[self.KEY_F_TIF_T_MIN]
            res["features"][j][self.KEY_F_TIF_T_MAX] = jdict[self.KEY_F_TIF_T_MAX]
            res["features"][j][self.KEY_F_TIF_I_MIN] = jdict[self.KEY_F_TIF_I_MIN]
            res["features"][j][self.KEY_F_TIF_I_MAX] = jdict[self.KEY_F_TIF_I_MAX]
            res["features"][j][self.KEY_F_TIF_F_MIN] = jdict[self.KEY_F_TIF_F_MIN]
            res["features"][j][self.KEY_F_TIF_F_MAX] = jdict[self.KEY_F_TIF_F_MAX]

        res["classes"] = {
            k: {
                self.KEY_C_INIT: kdict[self.KEY_C_INIT],
                self.KEY_C_NAME: kdict[self.KEY_C_NAME],
                self.KEY_C_TIF_T_MIN: kdict[self.KEY_C_TIF_T_MIN],
                self.KEY_C_TIF_T_MAX: kdict[self.KEY_C_TIF_T_MAX],
                self.KEY_C_TIF_I_MIN: kdict[self.KEY_C_TIF_I_MIN],
                self.KEY_C_TIF_I_MAX: kdict[self.KEY_C_TIF_I_MAX],
                self.KEY_C_TIF_F_MIN: kdict[self.KEY_C_TIF_F_MIN],
                self.KEY_C_TIF_F_MAX: kdict[self.KEY_C_TIF_F_MAX],
                self.KEY_C_COUNT_R: kdict[self.KEY_C_COUNT_R],
                self.KEY_C_MIN_R: str(kdict[self.KEY_C_MIN_R]),
                self.KEY_C_MAX_R: str(kdict[self.KEY_C_MAX_R]),
                self.KEY_C_COUNT_X: kdict[self.KEY_C_COUNT_X],
                self.KEY_C_COUNT_X_GEN: kdict[self.KEY_C_COUNT_X_GEN],
            }
            for k, kdict in self.classes.items()
        }

        for j, jpdict in self.projections.items():
            for p, pdict in jpdict.items():

                res["projections"][j][p][self.KEY_P_COUNT_X_GEN] = pdict[
                    self.KEY_P_COUNT_X_GEN
                ]

                res["projections"][j][p][self.KEY_P_CP] = {
                    k: {
                        self.KEY_CP_TIF_T: self.class_projections[k][j][p][
                            self.KEY_CP_TIF_T
                        ],
                        self.KEY_CP_TIF_I: self.class_projections[k][j][p][
                            self.KEY_CP_TIF_I
                        ],
                        self.KEY_CP_TIF_F: self.class_projections[k][j][p][
                            self.KEY_CP_TIF_F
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

    def __init_from_dict(
        self,
        X_info,
        X_features,
        X_classes,
        X_projections,
        X_class_projections,
        X_regions,
        X_class_regions,
        cnames,
        is_standalone,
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

            if is_standalone:
                # Without downscaling, using a standalone 'class_projections' dict

                for k, kdict in self.classes.items():

                    kdict[self.KEY_C_TIF_T_MIN] = X_classes[k][self.KEY_C_TIF_T_MIN]
                    kdict[self.KEY_C_TIF_T_MAX] = X_classes[k][self.KEY_C_TIF_T_MAX]
                    kdict[self.KEY_C_TIF_I_MIN] = X_classes[k][self.KEY_C_TIF_I_MIN]
                    kdict[self.KEY_C_TIF_I_MAX] = X_classes[k][self.KEY_C_TIF_I_MAX]
                    kdict[self.KEY_C_TIF_F_MIN] = X_classes[k][self.KEY_C_TIF_F_MIN]
                    kdict[self.KEY_C_TIF_F_MAX] = X_classes[k][self.KEY_C_TIF_F_MAX]

                for j, jdict in self.features.items():

                    jdict[self.KEY_F_TIF_T_MIN] = X_features[j][self.KEY_F_TIF_T_MIN]
                    jdict[self.KEY_F_TIF_T_MAX] = X_features[j][self.KEY_F_TIF_T_MAX]
                    jdict[self.KEY_F_TIF_I_MIN] = X_features[j][self.KEY_F_TIF_I_MIN]
                    jdict[self.KEY_F_TIF_I_MAX] = X_features[j][self.KEY_F_TIF_I_MAX]
                    jdict[self.KEY_F_TIF_F_MIN] = X_features[j][self.KEY_F_TIF_F_MIN]
                    jdict[self.KEY_F_TIF_F_MAX] = X_features[j][self.KEY_F_TIF_F_MAX]

                    for p, pdict in self.projections[j].items():

                        pdict[self.KEY_P_COUNT_X_GEN] = X_projections[j][p][
                            self.KEY_P_COUNT_X_GEN
                        ]

                        for k, kjpdict in self.class_projections.items():
                            if p in X_class_projections[k][j]:

                                kjpdict[j][p] = {
                                    self.KEY_CP_TIF_T: X_class_projections[k][j][p][
                                        self.KEY_CP_TIF_T
                                    ],
                                    self.KEY_CP_TIF_I: X_class_projections[k][j][p][
                                        self.KEY_CP_TIF_I
                                    ],
                                    self.KEY_CP_TIF_F: X_class_projections[k][j][p][
                                        self.KEY_CP_TIF_F
                                    ],
                                }

            else:
                # Without downscaling, using 'class_projections' as subdict inside 'projections' dict

                for k, kdict in self.classes.items():

                    kdict[self.KEY_C_TIF_T_MIN] = float(
                        X_classes[k][self.KEY_C_TIF_T_MIN]
                    )
                    kdict[self.KEY_C_TIF_T_MAX] = float(
                        X_classes[k][self.KEY_C_TIF_T_MAX]
                    )
                    kdict[self.KEY_C_TIF_I_MIN] = float(
                        X_classes[k][self.KEY_C_TIF_I_MIN]
                    )
                    kdict[self.KEY_C_TIF_I_MAX] = float(
                        X_classes[k][self.KEY_C_TIF_I_MAX]
                    )
                    kdict[self.KEY_C_TIF_F_MIN] = float(
                        X_classes[k][self.KEY_C_TIF_F_MIN]
                    )
                    kdict[self.KEY_C_TIF_F_MAX] = float(
                        X_classes[k][self.KEY_C_TIF_F_MAX]
                    )

                for j, jdict in self.features.items():

                    jdict[self.KEY_F_TIF_T_MIN] = float(
                        X_features[j][self.KEY_F_TIF_T_MIN]
                    )
                    jdict[self.KEY_F_TIF_T_MAX] = float(
                        X_features[j][self.KEY_F_TIF_T_MAX]
                    )
                    jdict[self.KEY_F_TIF_I_MIN] = float(
                        X_features[j][self.KEY_F_TIF_I_MIN]
                    )
                    jdict[self.KEY_F_TIF_I_MAX] = float(
                        X_features[j][self.KEY_F_TIF_I_MAX]
                    )
                    jdict[self.KEY_F_TIF_F_MIN] = float(
                        X_features[j][self.KEY_F_TIF_F_MIN]
                    )
                    jdict[self.KEY_F_TIF_F_MAX] = float(
                        X_features[j][self.KEY_F_TIF_F_MAX]
                    )

                    for p, pdict in self.projections[j].items():

                        pdict[self.KEY_P_COUNT_X_GEN] = int(
                            X_projections[j][p][self.KEY_P_COUNT_X_GEN]
                        )

                        for k, kjpdict in X_class_projections[j][p][
                            self.KEY_P_CP
                        ].items():

                            self.class_projections[int(k)][j][p] = {
                                self.KEY_CP_TIF_T: float(kjpdict[self.KEY_CP_TIF_T]),
                                self.KEY_CP_TIF_I: float(kjpdict[self.KEY_CP_TIF_I]),
                                self.KEY_CP_TIF_F: float(kjpdict[self.KEY_CP_TIF_F]),
                            }

        else:
            # With downscaling

            for k, kdict in self.classes.items():

                kdict[self.KEY_C_TIF_T_MIN] = 1.0
                kdict[self.KEY_C_TIF_T_MAX] = 0.0
                kdict[self.KEY_C_TIF_I_MIN] = 1.0
                kdict[self.KEY_C_TIF_I_MAX] = 0.0
                kdict[self.KEY_C_TIF_F_MIN] = 1.0
                kdict[self.KEY_C_TIF_F_MAX] = 0.0

            for j, jdict in self.features.items():

                jdict[self.KEY_F_TIF_T_MIN] = 1.0
                jdict[self.KEY_F_TIF_T_MAX] = 0.0
                jdict[self.KEY_F_TIF_I_MIN] = 1.0
                jdict[self.KEY_F_TIF_I_MAX] = 0.0
                jdict[self.KEY_F_TIF_F_MIN] = 1.0
                jdict[self.KEY_F_TIF_F_MAX] = 0.0

            if is_standalone:
                # With downscaling, using a standalone 'class_projections' dict

                for j, jdict in self.features.items():
                    for p, pdict in self.projections[j].items():

                        pdict[self.KEY_P_COUNT_X_GEN] = X_projections[j][p][
                            self.KEY_P_COUNT_X_GEN
                        ]

                        for k, kdict in self.classes.items():
                            if p in X_class_projections[k][j]:

                                self.class_projections[k][j][p] = {
                                    self.KEY_CP_TIF_T: X_class_projections[k][j][p][
                                        self.KEY_CP_TIF_T
                                    ],
                                    self.KEY_CP_TIF_I: X_class_projections[k][j][p][
                                        self.KEY_CP_TIF_I
                                    ],
                                    self.KEY_CP_TIF_F: X_class_projections[k][j][p][
                                        self.KEY_CP_TIF_F
                                    ],
                                }

                                tif = self.class_projections[k][j][p]

                                if tif[self.KEY_CP_TIF_T] < kdict[self.KEY_C_TIF_T_MIN]:
                                    kdict[self.KEY_C_TIF_T_MIN] = tif[self.KEY_CP_TIF_T]
                                elif (
                                    tif[self.KEY_CP_TIF_T] > kdict[self.KEY_C_TIF_T_MAX]
                                ):
                                    kdict[self.KEY_C_TIF_T_MAX] = tif[self.KEY_CP_TIF_T]

                                if tif[self.KEY_CP_TIF_I] < kdict[self.KEY_C_TIF_I_MIN]:
                                    kdict[self.KEY_C_TIF_I_MIN] = tif[self.KEY_CP_TIF_I]
                                elif (
                                    tif[self.KEY_CP_TIF_I] > kdict[self.KEY_C_TIF_I_MAX]
                                ):
                                    kdict[self.KEY_C_TIF_I_MAX] = tif[self.KEY_CP_TIF_I]

                                if tif[self.KEY_CP_TIF_F] < kdict[self.KEY_C_TIF_F_MIN]:
                                    kdict[self.KEY_C_TIF_F_MIN] = tif[self.KEY_CP_TIF_F]
                                elif (
                                    tif[self.KEY_CP_TIF_F] > kdict[self.KEY_C_TIF_F_MAX]
                                ):
                                    kdict[self.KEY_C_TIF_F_MAX] = tif[self.KEY_CP_TIF_F]

                                if tif[self.KEY_CP_TIF_T] < jdict[self.KEY_F_TIF_T_MIN]:
                                    jdict[self.KEY_F_TIF_T_MIN] = tif[self.KEY_CP_TIF_T]
                                elif (
                                    tif[self.KEY_CP_TIF_T] > jdict[self.KEY_F_TIF_T_MAX]
                                ):
                                    jdict[self.KEY_F_TIF_T_MAX] = tif[self.KEY_CP_TIF_T]

                                if tif[self.KEY_CP_TIF_I] < jdict[self.KEY_F_TIF_I_MIN]:
                                    jdict[self.KEY_F_TIF_I_MIN] = tif[self.KEY_CP_TIF_I]
                                elif (
                                    tif[self.KEY_CP_TIF_I] > jdict[self.KEY_F_TIF_I_MAX]
                                ):
                                    jdict[self.KEY_F_TIF_I_MAX] = tif[self.KEY_CP_TIF_I]

                                if tif[self.KEY_CP_TIF_F] < jdict[self.KEY_F_TIF_F_MIN]:
                                    jdict[self.KEY_F_TIF_F_MIN] = tif[self.KEY_CP_TIF_F]
                                elif (
                                    tif[self.KEY_CP_TIF_F] > jdict[self.KEY_F_TIF_F_MAX]
                                ):
                                    jdict[self.KEY_F_TIF_F_MAX] = tif[self.KEY_CP_TIF_F]

            else:
                # With downscaling, using 'class_projections' as subdict inside 'projections' dict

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
                                self.KEY_CP_TIF_T: float(kjpdict[self.KEY_CP_TIF_T]),
                                self.KEY_CP_TIF_I: float(kjpdict[self.KEY_CP_TIF_I]),
                                self.KEY_CP_TIF_F: float(kjpdict[self.KEY_CP_TIF_F]),
                            }

                            tif = self.class_projections[k][j][p]
                            kdict = self.classes[k]

                            if tif[self.KEY_CP_TIF_T] < kdict[self.KEY_C_TIF_T_MIN]:
                                kdict[self.KEY_C_TIF_T_MIN] = tif[self.KEY_CP_TIF_T]
                            elif tif[self.KEY_CP_TIF_T] > kdict[self.KEY_C_TIF_T_MAX]:
                                kdict[self.KEY_C_TIF_T_MAX] = tif[self.KEY_CP_TIF_T]

                            if tif[self.KEY_CP_TIF_I] < kdict[self.KEY_C_TIF_I_MIN]:
                                kdict[self.KEY_C_TIF_I_MIN] = tif[self.KEY_CP_TIF_I]
                            elif tif[self.KEY_CP_TIF_I] > kdict[self.KEY_C_TIF_I_MAX]:
                                kdict[self.KEY_C_TIF_I_MAX] = tif[self.KEY_CP_TIF_I]

                            if tif[self.KEY_CP_TIF_F] < kdict[self.KEY_C_TIF_F_MIN]:
                                kdict[self.KEY_C_TIF_F_MIN] = tif[self.KEY_CP_TIF_F]
                            elif tif[self.KEY_CP_TIF_F] > kdict[self.KEY_C_TIF_F_MAX]:
                                kdict[self.KEY_C_TIF_F_MAX] = tif[self.KEY_CP_TIF_F]

                            if tif[self.KEY_CP_TIF_T] < jdict[self.KEY_F_TIF_T_MIN]:
                                jdict[self.KEY_F_TIF_T_MIN] = tif[self.KEY_CP_TIF_T]
                            elif tif[self.KEY_CP_TIF_T] > jdict[self.KEY_F_TIF_T_MAX]:
                                jdict[self.KEY_F_TIF_T_MAX] = tif[self.KEY_CP_TIF_T]

                            if tif[self.KEY_CP_TIF_I] < jdict[self.KEY_F_TIF_I_MIN]:
                                jdict[self.KEY_F_TIF_I_MIN] = tif[self.KEY_CP_TIF_I]
                            elif tif[self.KEY_CP_TIF_I] > jdict[self.KEY_F_TIF_I_MAX]:
                                jdict[self.KEY_F_TIF_I_MAX] = tif[self.KEY_CP_TIF_I]

                            if tif[self.KEY_CP_TIF_F] < jdict[self.KEY_F_TIF_F_MIN]:
                                jdict[self.KEY_F_TIF_F_MIN] = tif[self.KEY_CP_TIF_F]
                            elif tif[self.KEY_CP_TIF_F] > jdict[self.KEY_F_TIF_F_MAX]:
                                jdict[self.KEY_F_TIF_F_MAX] = tif[self.KEY_CP_TIF_F]

        # ------------------------------

        self.class_regions = {k: {} for k in self.classes}

        if self._downscaling == 1:
            # Without downscaling

            if is_standalone:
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

            if is_standalone:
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

    def __init_from_input(
        self,
        base_regions,
        model,
        cnames,
        is_classification,
        quantity,
    ):

        if not callable(model):
            raise ValueError(
                "The 'model' argument must be a callable function"
                + " that returns predictions for a 2D array-like of data instances"
            )

        Xbase = self.generate(
            base_regions, quantity=quantity, realistic=False, return_list=True
        )

        try:
            ybase = model(Xbase)
        except Exception as e:
            raise ValueError(
                "The 'model' function had an error when called"
                + " with a 2D array-like of the base data instances"
            ) from e

        try:
            ybase = np.array(ybase, copy=None, ndmin=1)
        except Exception as e:
            raise TypeError(
                "The 'model' function must return a 1D array-like of predictions in the (n_rows, ) shape"
            ) from e

        if len(ybase.shape) != 1 or ybase.shape[0] != len(Xbase):
            raise TypeError(
                "The 'model' function must return a 1D array-like of predictions in the (n_rows, ) shape,"
                + " where n_rows matches the input 2D array-like"
            )

        # ------------------------------

        gen_regions = self.permutate(return_list=True, return_by_tuple=True)

        Xgen = self.generate(
            gen_regions, quantity=quantity, realistic=False, return_list=True
        )

        if len(Xgen) != len(gen_regions) * quantity:
            raise ValueError(
                "The 'quantity' argument has a value that is not supported yet"
            )

        try:
            ygen = model(Xgen)
        except Exception as e:
            raise ValueError(
                "The 'model' function had an error when called"
                + " with a 2D array-like of generated data instances"
            ) from e

        try:
            ygen = np.array(ygen, copy=None, ndmin=1)
        except Exception as e:
            raise TypeError(
                "The 'model' function must return a 1D array-like of predictions in the (n_rows, ) shape"
            ) from e

        if len(ygen.shape) != 1 or ygen.shape[0] != len(Xgen):
            raise TypeError(
                "The 'model' function must return a 1D array-like of predictions in the (n_rows, ) shape,"
                + " where n_rows matches the input 2D array-like"
            )

        # ------------------------------

        if is_classification:
            # For classification tasks
            try:
                ynames, ybase, ycounts = np.unique(
                    ybase, return_inverse=True, return_counts=True
                )
            except Exception as e:
                raise TypeError(
                    "The 'model' function must return a 1D array-like of predictions in the (n_rows, ) shape"
                ) from e

            ybase = ybase.astype(int)

            try:
                ygennames, ygen, ygencounts = np.unique(
                    ygen, return_inverse=True, return_counts=True
                )
            except Exception as e:
                raise TypeError(
                    "The 'model' function must return a 1D array-like of predictions in the (n_rows, ) shape"
                ) from e

            ygen = ygen.astype(int)

            if cnames is None:
                # With y, using its values as class names
                try:
                    cnames = [str(item.item()) for item in ynames]
                except Exception as e:
                    raise TypeError(
                        "The 'model' function must return adequate predictions or class names"
                    ) from e

                try:
                    cgennames = [str(item.item()) for item in ygennames]
                except Exception as e:
                    raise TypeError(
                        "The 'model' function must return adequate predictions or class names"
                    ) from e

                if cnames != cgennames:
                    raise ValueError(
                        "The 'model' function assigned the generated data instances"
                        + " to different labels than the original data instances"
                        + " . This is not supported yet"
                    )

            else:
                # With y, using provided class names
                if len(cnames) != len(ynames):
                    raise ValueError(
                        "The 'cnames' argument must be an array-like"
                        + " of class names in the (n_classes, ) shape,"
                        + " where n_classes matches the 'model' function"
                    )

                if len(ynames) != len(ygennames):
                    raise ValueError(
                        "The 'model' function assigned the generated data instances"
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

                ybase = self.__analyze_recursive(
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
                    "The 'model' function must predict continuous values when 'classification'=False"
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
                    "The 'model' function must predict continuous values when 'classification'=False"
                ) from e

            ygennames, ygencounts = np.unique(ygen, return_counts=True)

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

        for j, jdict in self.features.items():

            jdict[self.KEY_F_TIF_T_MIN] = 1.0
            jdict[self.KEY_F_TIF_T_MAX] = 0.0
            jdict[self.KEY_F_TIF_I_MIN] = 1.0
            jdict[self.KEY_F_TIF_I_MAX] = 0.0
            jdict[self.KEY_F_TIF_F_MIN] = 1.0
            jdict[self.KEY_F_TIF_F_MAX] = 0.0

        for k, kdict in self.classes.items():
            kdict[self.KEY_C_MIN_R] = self._max_region
            kdict[self.KEY_C_MAX_R] = self._min_region
            kdict[self.KEY_C_TIF_T_MIN] = 1.0
            kdict[self.KEY_C_TIF_T_MAX] = 0.0
            kdict[self.KEY_C_TIF_I_MIN] = 1.0
            kdict[self.KEY_C_TIF_I_MAX] = 0.0
            kdict[self.KEY_C_TIF_F_MIN] = 1.0
            kdict[self.KEY_C_TIF_F_MAX] = 0.0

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

        for k, kjpdict in self.class_projections.items():
            kdict = self.classes[k]

            for r in self.class_regions[k]:

                # Include both base_regions and gen_regions for min and max region
                if r < self.classes[k][self.KEY_C_MIN_R]:
                    self.classes[k][self.KEY_C_MIN_R] = r

                elif r > self.classes[k][self.KEY_C_MAX_R]:
                    self.classes[k][self.KEY_C_MAX_R] = r

                for j, p in enumerate(r):

                    # Temporary value stored in Truth: (p int k)
                    if p in kjpdict[j]:
                        while p != 0:
                            kjpdict[j][p][self.KEY_CP_TIF_T] += 1
                            p = p // 10

                    else:
                        while p != 0:
                            if p in kjpdict[j]:
                                kjpdict[j][p][self.KEY_CP_TIF_T] += 1
                            else:
                                kjpdict[j][p] = {self.KEY_CP_TIF_T: 1}
                            p = p // 10

            for j, jpdict in kjpdict.items():
                for p, pdict in jpdict.items():

                    # Indeterminacy = (Np int k') / Np
                    # Calculated via: (Np - (Np int k)) / Np
                    pdict[self.KEY_CP_TIF_I] = 0.0
                    divisor = 0

                    for temp in (p + 1, p - 1):
                        if temp in jpdict:

                            pdict[self.KEY_CP_TIF_I] += (
                                self.projections[j][temp][self.KEY_P_COUNT_R]
                                - jpdict[temp][self.KEY_CP_TIF_T]
                            )
                            divisor += self.projections[j][temp][self.KEY_P_COUNT_R]

                    if divisor != 0:
                        pdict[self.KEY_CP_TIF_I] /= divisor

                    if pdict[self.KEY_CP_TIF_I] < kdict[self.KEY_C_TIF_I_MIN]:
                        kdict[self.KEY_C_TIF_I_MIN] = pdict[self.KEY_CP_TIF_I]

                    elif pdict[self.KEY_CP_TIF_I] > kdict[self.KEY_C_TIF_I_MAX]:
                        kdict[self.KEY_C_TIF_I_MAX] = pdict[self.KEY_CP_TIF_I]

                    if (
                        pdict[self.KEY_CP_TIF_I]
                        < self.features[j][self.KEY_F_TIF_I_MIN]
                    ):
                        self.features[j][self.KEY_F_TIF_I_MIN] = pdict[
                            self.KEY_CP_TIF_I
                        ]

                    elif (
                        pdict[self.KEY_CP_TIF_I]
                        > self.features[j][self.KEY_F_TIF_I_MAX]
                    ):
                        self.features[j][self.KEY_F_TIF_I_MAX] = pdict[
                            self.KEY_CP_TIF_I
                        ]

                    # Falsity = (p int k') / k'
                    # Calculated via: (p - (p int k)) / (total - k)
                    pdict[self.KEY_CP_TIF_F] = (
                        self.projections[j][p][self.KEY_P_COUNT_R]
                        - pdict[self.KEY_CP_TIF_T]
                    )
                    divisor = self.info[self.KEY_I_COUNT_R] - kdict[self.KEY_C_COUNT_R]

                    if divisor != 0:
                        pdict[self.KEY_CP_TIF_F] /= divisor

                    if pdict[self.KEY_CP_TIF_F] < kdict[self.KEY_C_TIF_F_MIN]:
                        kdict[self.KEY_C_TIF_F_MIN] = pdict[self.KEY_CP_TIF_F]

                    elif pdict[self.KEY_CP_TIF_F] > kdict[self.KEY_C_TIF_F_MAX]:
                        kdict[self.KEY_C_TIF_F_MAX] = pdict[self.KEY_CP_TIF_F]

                    if (
                        pdict[self.KEY_CP_TIF_F]
                        < self.features[j][self.KEY_F_TIF_F_MIN]
                    ):
                        self.features[j][self.KEY_F_TIF_F_MIN] = pdict[
                            self.KEY_CP_TIF_F
                        ]

                    elif (
                        pdict[self.KEY_CP_TIF_F]
                        > self.features[j][self.KEY_F_TIF_F_MAX]
                    ):
                        self.features[j][self.KEY_F_TIF_F_MAX] = pdict[
                            self.KEY_CP_TIF_F
                        ]

            for j, jpdict in kjpdict.items():
                for p, pdict in jpdict.items():

                    # Truth = (p int k) / p
                    # Only calculated after temporary value is safely used in I and F
                    pdict[self.KEY_CP_TIF_T] /= self.projections[j][p][
                        self.KEY_P_COUNT_R
                    ]

                    if pdict[self.KEY_CP_TIF_T] < kdict[self.KEY_C_TIF_T_MIN]:
                        kdict[self.KEY_C_TIF_T_MIN] = pdict[self.KEY_CP_TIF_T]

                    elif pdict[self.KEY_CP_TIF_T] > kdict[self.KEY_C_TIF_T_MAX]:
                        kdict[self.KEY_C_TIF_T_MAX] = pdict[self.KEY_CP_TIF_T]

                    if (
                        pdict[self.KEY_CP_TIF_T]
                        < self.features[j][self.KEY_F_TIF_T_MIN]
                    ):
                        self.features[j][self.KEY_F_TIF_T_MIN] = pdict[
                            self.KEY_CP_TIF_T
                        ]

                    elif (
                        pdict[self.KEY_CP_TIF_T]
                        > self.features[j][self.KEY_F_TIF_T_MAX]
                    ):
                        self.features[j][self.KEY_F_TIF_T_MAX] = pdict[
                            self.KEY_CP_TIF_T
                        ]

    def summary(self, plotter=None, features=None, classes=None):

        if plotter is not None:
            from spata.base.plotter import Plotter

            if not isinstance(plotter, Plotter):
                try:
                    plotter = bool(plotter)
                except Exception as e:
                    raise TypeError(
                        "The 'plotter' argument must be a Plotter object or a boolean"
                    ) from e

                if plotter:
                    plotter = Plotter()
                else:
                    plotter = None

        if classes is None:
            classes = [k for k in range(len(self.classes))]
        else:
            try:
                classes = [int(item) for item in classes]
            except Exception as e:
                raise TypeError(
                    "The 'classes' argument must be an array-like of class indices"
                ) from e

            if len(classes) == 0:
                raise ValueError("The 'classes' argument must not be empty")

            for k in classes:
                if k not in self.classes:
                    raise ValueError(
                        "The 'classes' argument contains invalid class indices"
                    )

        if features is None:
            features = [j for j in range(len(self.features))]

            # # Include base_regions, but exclude gen_regions from visualization
            # miniregions = {
            #     k: {
            #         r: rdict[self.KEY_CR_COUNT_X]
            #         for r, rdict in krdict.items()
            #         if rdict[self.KEY_CR_COUNT_X] != 0
            #     }
            #     for k, krdict in self.class_regions.items()
            # }

            miniregions = {
                k: {
                    r: rdict[self.KEY_CR_COUNT_X] + rdict[self.KEY_CR_COUNT_X_GEN]
                    for r, rdict in krdict.items()
                }
                for k, krdict in self.class_regions.items()
            }

        else:
            try:
                features = [int(item) for item in features]
            except Exception as e:
                raise TypeError(
                    "The 'features' argument must be an array-like of feature indices"
                ) from e

            if len(features) == 0:
                raise ValueError("The 'features' argument must not be empty")

            for j in features:
                if j not in self.features:
                    raise ValueError(
                        "The 'features' argument contains invalid feature indices"
                    )

            miniregions = {k: {} for k in classes}

            for k in classes:
                for r, rdict in self.class_regions[k].items():

                    # # Include base_regions, but exclude gen_regions from visualization
                    # if rdict[self.KEY_CR_COUNT_X] != 0:
                    #     tup = tuple(r[j] for j in features)
                    #     if tup in miniregions[k]:
                    #         miniregions[k][tup] += rdict[self.KEY_CR_COUNT_X]
                    #     else:
                    #         miniregions[k][tup] = rdict[self.KEY_CR_COUNT_X]

                    tup = tuple(r[j] for j in features)

                    if tup in miniregions[k]:
                        miniregions[k][tup] += (
                            rdict[self.KEY_CR_COUNT_X] + rdict[self.KEY_CR_COUNT_X_GEN]
                        )
                    else:
                        miniregions[k][tup] = (
                            rdict[self.KEY_CR_COUNT_X] + rdict[self.KEY_CR_COUNT_X_GEN]
                        )

        if plotter is not None:
            # # Include base_regions, but exclude gen_regions from visualization
            # alpha_scaling = 0.8 / self.info[self.KEY_I_COUNT_X]

            alpha_scaling = 0.8 / (
                self.info[self.KEY_I_COUNT_X] + self.info[self.KEY_I_COUNT_X_GEN]
            )

            minilines = {k: {} for k in classes}

            for k in classes:
                for r, val in miniregions[k].items():
                    for minij in range(len(features)):
                        minitup = [0 for _ in range(len(features))]

                        if minij == 0:
                            minitup[0] = r[0]
                            minitup[-1] = r[-1]
                        else:
                            minitup[minij - 1] = r[minij - 1]
                            minitup[minij] = r[minij]

                        minitup = tuple(minitup)

                        if minitup in minilines[k]:
                            minilines[k][minitup] += val
                        else:
                            minilines[k][minitup] = val

            fig = plotter(
                lines=[
                    [[item / self._scaling for item in tup] for tup in krdict]
                    for krdict in minilines.values()
                ],
                alphas=[
                    [item * alpha_scaling + 0.2 for item in krdict.values()]
                    for krdict in minilines.values()
                ],
                # alphas=[
                #     [
                #         (item * 0.8 / self.classes[k][self.KEY_C_COUNT_X]) + 0.2
                #         for item in krdict.values()
                #     ]
                #     for k, krdict in minilines.items()
                # ],
                vertice_labels=[self.features[j][self.KEY_F_NAME] for j in features],
                button_labels=[self.classes[k][self.KEY_C_NAME] for k in classes],
                verify=False,
            )

            return miniregions, fig

        return miniregions
