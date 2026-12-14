"""spata.base.card"""

import time
import math
import json
import itertools
import numpy as np

from spata import __version__
from spata.base.plotter import Plotter


class Card:
    """Card"""

    CONFIG_I_GRANULARITY_DEFAULT = 3

    CONFIG_I_NAME_DEFAULT = "Card"
    CONFIG_I_NAME_LENGTH = 100

    CONFIG_F_NAME_DEFAULT = "f"
    CONFIG_F_NAME_LENGTH = 20

    CONFIG_BINS_DECIMAL_CASES_DEFAULT = 3
    CONFIG_RESULTS_DECIMAL_CASES_DEFAULT = 3

    # ------------------------------

    KEY_I_NAME = "name"
    KEY_I_GRANULARITY = "granularity"
    KEY_I_STORE_DTYPE = "dtype_optimized"
    KEY_I_SAFE_DTYPE = "dtype_safe"
    KEY_I_COUNT_F = "n_features"
    KEY_I_COUNT_P = "n_projections"
    KEY_I_COUNT_R = "n_regions"
    KEY_I_COUNT_X = "n_instances"

    KEY_F_INIT = "init"
    KEY_F_NAME = "name"
    KEY_F_TYPE = "type"
    KEY_F_DTYPE = "dtype"
    KEY_F_COUNT_P = "n_projections"
    KEY_F_MIN_P = "projection_min"
    KEY_F_MAX_P = "projection_max"

    KEY_P_BIN_MIN = "bin_min"
    KEY_P_BIN_MAX = "bin_max"
    KEY_P_COUNT_R = "n_regions"
    KEY_P_COUNT_X = "n_instances"

    KEY_R_COUNT_X = "n_instances"

    # ------------------------------

    VAL_F_INIT_CONFIGURED = "configured"
    VAL_F_INIT_INFERRED = "inferred"

    VALS_F_INIT = (
        VAL_F_INIT_CONFIGURED,
        VAL_F_INIT_INFERRED,
    )

    VAL_F_TYPE_CONTINUOUS = "continuous"
    VAL_F_TYPE_DISCRETE = "discrete"
    VAL_F_TYPE_BOOLEAN = "boolean"
    VAL_F_TYPE_CATEGORICAL = "categorical"

    VALS_F_TYPE = (
        VAL_F_TYPE_CONTINUOUS,
        VAL_F_TYPE_DISCRETE,
        VAL_F_TYPE_BOOLEAN,
        VAL_F_TYPE_CATEGORICAL,
    )

    # ------------------------------

    BIN_1 = 1
    BIN_2 = 2
    BIN_3 = 3
    BIN_4 = 4
    BIN_5 = 5
    BIN_6 = 6
    BIN_7 = 7
    BIN_8 = 8
    BIN_9 = 9

    BINS_ASC = (BIN_1, BIN_2, BIN_3, BIN_4, BIN_5, BIN_6, BIN_7, BIN_8, BIN_9)
    BINS_DESC = (BIN_9, BIN_8, BIN_7, BIN_6, BIN_5, BIN_4, BIN_3, BIN_2, BIN_1)

    # ------------------------------

    def __init__(
        self,
        X,
        granularity=None,
        name=None,
        fnames=None,
        fdtypes=None,
        verbose=False,
        seed=False,
        n_jobs=False,
        keep_base=True,
    ):
        self.timestamp = int(time.time())
        self.info = {}

        # ------------------------------

        if granularity is not None:
            try:
                granularity = int(granularity)
            except Exception as e:
                raise TypeError(
                    "The 'granularity' argument must be an integer value"
                ) from e

        if name is not None:
            try:
                name = str(name)
            except Exception as e:
                raise TypeError(
                    "The 'name' argument must be a short name for this Card"
                ) from e

        if fnames is not None:
            try:
                fnames = [str(item) for item in fnames]
            except Exception as e:
                raise TypeError(
                    "The 'fnames' argument must be an array-like of feature names"
                ) from e

        if fdtypes is not None:
            try:
                fdtypes = [np.dtype(item) for item in fdtypes]
            except Exception as e:
                raise TypeError(
                    "The 'fnames' argument must be an array-like of feature names"
                ) from e

            if fnames is not None and len(fdtypes) != len(fnames):
                raise TypeError(
                    "The 'fdtypes' argument must be an array-like of numpy dtypes"
                    + "  in the (n_features, ) shape, where n_features matches the 'fnames' argument"
                )

        # ------------------------------

        try:
            self.verbose = bool(verbose)
        except Exception as e:
            raise TypeError(
                "The 'verbose' argument must be False to remain silent,"
                + " or True to enable output logging"
            ) from e

        # ------------------------------

        if seed is None:
            self.seed = None

        elif isinstance(seed, bool):
            if seed:
                self.seed = np.random.default_rng()
            else:
                self.seed = None

        else:
            try:
                self.seed = np.random.default_rng(seed)
            except Exception as e:
                raise TypeError(
                    "The 'seed' argument must be False to remain deterministic,"
                    + " True to enable pseudo-random number generation,"
                    + " an integer value to create a reproducible numpy Generator,"
                    + " or an existing numpy Generator object to reuse it"
                ) from e

        # ------------------------------

        if isinstance(n_jobs, bool):
            if n_jobs:
                self.n_jobs = -1
            else:
                self.n_jobs = None

        else:
            try:
                self.n_jobs = int(n_jobs)
            except Exception as e:
                raise TypeError(
                    "The 'n_jobs' argument must be False to remain single-process,"
                    + " True to enable parallel processing with the 'joblib' package,"
                    + " or an integer value to specify the maximum parallel processes"
                ) from e

            if self.n_jobs == 0:
                self.n_jobs = 1

        if self.n_jobs:
            try:
                from joblib import effective_n_jobs

                self.n_jobs = effective_n_jobs(self.n_jobs)
            except Exception:
                raise ModuleNotFoundError(
                    "Parallel processing requires the 'joblib' package."
                    + " Install this optional dependency with 'pip install spata[jobs]'"
                )

        # ------------------------------

        try:
            keep_base = bool(keep_base)
        except Exception as e:
            raise TypeError(
                "The 'keep_base' argument must be False to remain a standalone Card,"
                + " or True to also store base input for DataCards/ModelCards"
            ) from e

        # ------------------------------

        if isinstance(X, Card):
            # self.info[self.KEY_I_INIT] = self.VAL_I_INIT_BYCLONE

            self.__init_from_dict(
                X.info,
                X.features,
                X.projections,
                X.regions,
                granularity,
                name,
                fnames,
                fdtypes,
                keep_base,
                X.base if hasattr(X, "base") else None,
            )

        elif isinstance(X, dict) and "type" in X and X["type"] == "spata":
            # self.info[self.KEY_I_INIT] = self.VAL_I_INIT_BYDICT

            try:
                X_info = X["info"]
            except Exception as e:
                raise ValueError("The 'info' attribute is missing") from e

            try:
                X_features = {int(j): jdict for j, jdict in X["features"].items()}
            except Exception as e:
                raise ValueError(
                    "The 'features' attribute must contain integer-only feature indices"
                ) from e

            try:
                X_projections = {
                    int(j): {int(p): pdict for p, pdict in jpdict.items()}
                    for j, jpdict in X["projections"].items()
                }
            except Exception as e:
                raise ValueError(
                    "The 'projections' attribute must contain integer-only feature indices and projection indices"
                ) from e

            try:
                X_regions = {
                    tuple(int(val) for val in str(r)[1:-1].split(",")): rdict
                    for r, rdict in X["regions"].items()
                }
            except Exception as e:
                raise ValueError(
                    "The 'regions' attribute must contain tuples of integer-only projection indices"
                ) from e

            self.__init_from_dict(
                X_info,
                X_features,
                X_projections,
                X_regions,
                granularity,
                name,
                fnames,
                fdtypes,
                keep_base,
                None,
            )

        else:
            # self.info[self.KEY_I_INIT] = self.VAL_I_INIT_BYX

            self.__init_from_input(
                X,
                granularity,
                name,
                fnames,
                fdtypes,
                keep_base,
            )

        # ------------------------------

        self._min_region = tuple(
            self._min_projection for _ in range(len(self.features))
        )
        self._max_region = tuple(
            self._max_projection for _ in range(len(self.features))
        )

    # ------------------------------

    def __str__(self):
        return f"{self.__class__.__name__}({str(self.info)[1:-1]})"

    # ------------------------------

    def __eq__(self, other):
        if not isinstance(other, self.__class__):
            return False

        if self.hexdigest() != other.hexdigest():
            return False

        # if self.info != other.info:
        #     print("info")
        #     print(self.info)
        #     print(other.info)

        # if self.features != other.features:
        #     print("features")

        # temp1 = json.dumps(self.projections, sort_keys=True).encode("utf-8")
        # temp2 = json.dumps(other.projections, sort_keys=True).encode("utf-8")
        # if temp1 != temp2:
        #     print("projections")
        #     print(temp1)
        #     print(temp2)

        # str_regions = {str(r): rdict for r, rdict in self.regions.items()}
        # other_regions = {str(r): rdict for r, rdict in other.regions.items()}

        # if json.dumps(str_regions, sort_keys=True).encode("utf-8") != json.dumps(
        #     other_regions, sort_keys=True
        # ).encode("utf-8"):
        #     print("regions")

        return True

    # ------------------------------

    def hexdigest(self):
        if not hasattr(self, "__hexdigest"):
            from hashlib import sha3_256

            str_regions = {str(r): rdict for r, rdict in self.regions.items()}

            a = sha3_256()
            a.update(json.dumps(self.projections, sort_keys=True).encode("utf-8"))
            a.update(json.dumps(str_regions, sort_keys=True).encode("utf-8"))

            self.__hexdigest = a.hexdigest()

        return self.__hexdigest

    # ------------------------------

    def save(self, filepath=None):
        res = {
            "version": __version__,
            "timestamp": self.timestamp,
            "type": "spata",
            "subtype": "card",
            "hexdigest": self.hexdigest(),
            "subhexdigest": self.hexdigest(),
            "info": {
                # self.KEY_I_INIT: self.info[self.KEY_I_INIT],
                self.KEY_I_NAME: self.info[self.KEY_I_NAME],
                self.KEY_I_GRANULARITY: self.info[self.KEY_I_GRANULARITY],
                self.KEY_I_STORE_DTYPE: self.info[self.KEY_I_STORE_DTYPE],
                self.KEY_I_SAFE_DTYPE: self.info[self.KEY_I_SAFE_DTYPE],
                self.KEY_I_COUNT_F: self.info[self.KEY_I_COUNT_F],
                self.KEY_I_COUNT_P: self.info[self.KEY_I_COUNT_P],
                self.KEY_I_COUNT_X: self.info[self.KEY_I_COUNT_X],
                self.KEY_I_COUNT_R: self.info[self.KEY_I_COUNT_R],
            },
            "features": {
                j: {
                    self.KEY_F_INIT: jdict[self.KEY_F_INIT],
                    self.KEY_F_NAME: jdict[self.KEY_F_NAME],
                    self.KEY_F_TYPE: jdict[self.KEY_F_TYPE],
                    self.KEY_F_DTYPE: jdict[self.KEY_F_DTYPE],
                    self.KEY_F_COUNT_P: jdict[self.KEY_F_COUNT_P],
                    self.KEY_F_MIN_P: jdict[self.KEY_F_MIN_P],
                    self.KEY_F_MAX_P: jdict[self.KEY_F_MAX_P],
                }
                for j, jdict in self.features.items()
            },
            "projections": {
                j: {
                    p: {
                        self.KEY_P_BIN_MIN: pdict[self.KEY_P_BIN_MIN],
                        self.KEY_P_BIN_MAX: pdict[self.KEY_P_BIN_MAX],
                        self.KEY_P_COUNT_X: pdict[self.KEY_P_COUNT_X],
                        self.KEY_P_COUNT_R: pdict[self.KEY_P_COUNT_R],
                    }
                    for p, pdict in jpdict.items()
                }
                for j, jpdict in self.projections.items()
            },
            "regions": {
                str(r): {self.KEY_R_COUNT_X: rdict[self.KEY_R_COUNT_X]}
                for r, rdict in self.regions.items()
            },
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

    def plot(self, plotter=None, features=None):
        if plotter is None:
            plotter = Plotter()

        elif not isinstance(plotter, Plotter):
            raise TypeError(
                "The 'plotter' argument must be a custom Plotter object,"
                + " or None to use the default plot configuration"
            )

        miniregions, minicounts = self.unique_regions(
            features=features, return_counts=True
        )

        if features is None:
            features = list(self.features.keys())

        alpha_scaling = 0.8 / self.info[self.KEY_I_COUNT_X]

        minilines = {}

        for r, count in zip(miniregions, minicounts):
            for minij in range(len(features)):
                tup = [0 for _ in range(len(features))]

                if minij == 0:
                    tup[0] = r[0]
                    tup[-1] = r[-1]
                else:
                    tup[minij - 1] = r[minij - 1]
                    tup[minij] = r[minij]

                tup = tuple(tup)

                if tup in minilines:
                    minilines[tup] += count
                else:
                    minilines[tup] = count

        fig = plotter(
            lines=[[[item / self._scaling for item in tup] for tup in minilines]],
            alphas=[[item * alpha_scaling + 0.2 for item in minilines.values()]],
            vertice_labels=[self.features[int(j)][self.KEY_F_NAME] for j in features],
            button_labels=[" "],
            verify=False,
        )

        return fig

    # ------------------------------

    def unique_regions(
        self,
        regions=None,
        features=None,
        return_inverse=False,
        return_counts=False,
    ):
        return_inverse = bool(return_inverse)
        return_counts = bool(return_counts)
        lenself = len(self.features)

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

        # Use the regions of this Card
        if regions is None:
            # Keep all regions of this Card
            if len(features) == lenself:

                miniregions = list(self.regions.keys())

                if return_inverse:
                    miniinverse = list(range(len(self.regions)))

                if return_counts:
                    minicounts = [
                        rdict[self.KEY_R_COUNT_X] for rdict in self.regions.values()
                    ]

            # Filter regions of this Card
            else:
                miniregions = {}

                if return_inverse:
                    miniinverse = []
                if return_counts:
                    minicounts = []

                i = 0
                for r in self.regions:
                    tup = tuple(r[j] for j in features)

                    if tup in miniregions:
                        if return_inverse:
                            miniinverse.append(miniregions[tup])
                        if return_counts:
                            minicounts[miniregions[tup]] += self.regions[r][
                                self.KEY_R_COUNT_X
                            ]
                    else:
                        miniregions[tup] = i
                        if return_inverse:
                            miniinverse.append(i)
                        if return_counts:
                            minicounts.append(self.regions[r][self.KEY_R_COUNT_X])
                        i += 1

                miniregions = list(miniregions.keys())

            if return_inverse and return_counts:
                return miniregions, miniinverse, minicounts
            elif return_inverse:
                return miniregions, miniinverse
            elif return_counts:
                return miniregions, minicounts

            return miniregions

        # Use given regions of list/tuple/dict argument
        elif isinstance(regions, (list, tuple, dict)):
            if not regions:
                raise ValueError(
                    "The 'regions' argument must be None or a 2D array-like"
                    + " in the (n_regions, n_features) shape"
                )

            miniregions = {}

            if return_inverse:
                miniinverse = []
            if return_counts:
                minicounts = []

            i = 0

            # Keep all regions of list/tuple/dict argument
            if len(features) == lenself:
                for r in regions:
                    # But enforce simple filter to match features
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
                return miniregions, miniinverse, minicounts
            elif return_inverse:
                return miniregions, miniinverse
            elif return_counts:
                return miniregions, minicounts

            return miniregions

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
            # But enforce simple filter to match features
            elif regions.shape[1] > lenself:
                regions = regions[:, :lenself]

            res = np.unique(
                regions,
                return_index=True,
                return_inverse=bool(return_inverse),
                return_counts=bool(return_counts),
                axis=0,
                sorted=False,
            )

            order = np.argsort(res[1])
            miniregions = [tuple(r.tolist()) for r in np.take(res[0], order, axis=0)]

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

        # Invalid regions argument
        else:
            raise TypeError(
                "The 'regions' argument must be None or a 2D array-like"
                + " in the (n_regions, n_features) shape"
            )

    # ------------------------------

    def convert(
        self,
        X,
        return_list=True,
        return_by_feature=False,
        out_normalized=False,
        out_standardized=False,
    ):
        try:
            return_list = bool(return_list)
        except Exception as e:
            raise TypeError("The 'return_list' argument must be a boolean") from e

        try:
            return_by_feature = bool(return_by_feature)
        except Exception as e:
            raise TypeError("The 'return_by_feature' argument must be a boolean") from e

        if return_by_feature and return_list:
            raise ValueError(
                "The 'out_normalized' and 'out_standardized' arguments cannot be True at the same time"
            )

        try:
            out_normalized = bool(out_normalized)
        except Exception as e:
            raise TypeError("The 'out_normalized' argument must be a boolean") from e

        try:
            out_standardized = bool(out_standardized)
        except Exception as e:
            raise TypeError("The 'out_standardized' argument must be a boolean") from e

        if out_normalized and out_standardized:
            raise ValueError(
                "The 'out_normalized' and 'out_standardized' arguments cannot be True at the same time"
            )

        Xbycols, nrows, ncols = self.__prepare_input(X)

        if ncols < len(self.features):
            raise ValueError(
                "The array-like provided in 'X' contains less"
                + " features than this Card"
            )
        elif ncols > len(self.features):
            raise ValueError(
                "The array-like provided in 'X' contains more"
                + " features than this Card"
            )

        if return_by_feature or return_list:
            res = []
        else:
            res = np.empty(shape=(nrows, ncols), dtype=self.info[self.KEY_I_SAFE_DTYPE])

        for j in range(ncols):
            if Xbycols[j].dtype != self.features[j][self.KEY_F_DTYPE]:
                try:
                    Xbycols[j] = Xbycols[j].astype(
                        dtype=self.features[j][self.KEY_F_DTYPE]
                    )
                except Exception as e:
                    raise ValueError(
                        f"The 'X' argument contains an incompatible numpy dtype in feature {j}"
                    ) from e

            if return_by_feature or return_list:
                res.append(self.__convert_feature(Xbycols[j], j))
            else:
                res[:, j] = self.__convert_feature(Xbycols[j], j)

        if return_by_feature or return_list:
            if out_normalized:
                res = [farray / self._scaling for farray in res]

            elif out_standardized:
                res = [
                    (farray - self._center_projection) / self._scaling for farray in res
                ]
        else:
            if out_normalized:
                res = res / self._scaling

            elif out_standardized:
                res = (res - self._center_projection) / self._scaling

        if return_list:
            Xiter = np.nditer(tuple(res))

            res = [tuple(p.item() for p in tup) for tup in Xiter]

        return res

    # ------------------------------

    def generate(self, regions, quantity=1, realistic=True, return_list=True):
        try:
            quantity = int(quantity)
        except Exception as e:
            raise TypeError("The 'quantity' argument must be an integer value") from e

        if quantity < 1:
            raise ValueError("The 'quantity' argument must be 1 or higher")

        try:
            realistic = bool(realistic)
        except Exception as e:
            raise TypeError("The 'realistic' argument must be a boolean") from e

        if not isinstance(regions, (list, tuple, dict, np.ndarray)):
            raise TypeError(
                "The 'regions' argument must be a 2D array-like in the (n_regions, n_features) shape"
            )

        res = []

        usedp = {j: {} for j in self.projections}

        if quantity == 1:
            for r in regions:
                if len(r) > len(self.features):
                    raise ValueError(
                        "Regions to be generated must not have more features than this Card"
                    )

                ritem = []

                for j, p in enumerate(r):
                    if p not in self.projections[j]:
                        raise ValueError(
                            "Regions to be generated must use projections known by this Card"
                        )

                    if p not in usedp[j]:
                        usedp[j][p] = (
                            self.projections[j][p][self.KEY_P_BIN_MAX]
                            + self.projections[j][p][self.KEY_P_BIN_MIN]
                        ) / 2

                        if realistic:
                            if (
                                self.features[j][self.KEY_F_TYPE]
                                != self.VAL_F_TYPE_CONTINUOUS
                            ):
                                usedp[j][p] = round(usedp[j][p])

                    ritem.append(usedp[j][p])

                res.append(ritem)

        else:
            splits = quantity + 1

            for r in regions:
                if len(r) > len(self.features):
                    raise ValueError(
                        "Generated regions must not have more features than this Card"
                    )

                rarray = np.empty(shape=(quantity, len(r)), dtype=float)

                for j, p in enumerate(r):
                    if p not in self.projections[j]:
                        raise ValueError(
                            "Generated regions must use projections known by this Card"
                        )

                    if p in usedp[j]:
                        rarray[:, j] = usedp[j][p]

                    else:
                        step = (
                            self.projections[j][p][self.KEY_P_BIN_MAX]
                            - self.projections[j][p][self.KEY_P_BIN_MIN]
                        ) / (splits)

                        prevp = self.projections[j][p][self.KEY_P_BIN_MIN]

                        for i in range(quantity):
                            rarray[i, j] = prevp + step
                            prevp = rarray[i, j]

                        if realistic:
                            if (
                                self.features[j][self.KEY_F_TYPE]
                                != self.VAL_F_TYPE_CONTINUOUS
                            ):
                                rarray[:, j] = np.round(rarray[:, j])

                        usedp[j][p] = rarray[:, j]

                res.extend(rarray.tolist())

        return res

    # ------------------------------

    def permutate(self, return_list=True, return_by_tuple=False):
        temp = self.info[self.KEY_I_GRANULARITY] - 1

        pkeys = [
            [p for p in jpdict if math.floor(math.log10(p)) == temp]
            for jpdict in self.projections.values()
        ]

        res = list(itertools.product(*pkeys))

        if return_by_tuple:
            res = [tuple(r) for r in res]

        return res

    # ------------------------------

    def neighbourhood(self, region, proximity=1, limit=3, verify=True):
        if verify:
            if not isinstance(region, (list, tuple, np.ndarray)) or len(region) != len(
                self.features
            ):
                raise ValueError(
                    "The 'region' argument must be a 1D array-like"
                    + " in the (n_features,) shape"
                )

            for j, p in enumerate(region):
                if p not in self.features[j]:
                    raise ValueError(
                        "The 'region' argument must contain"
                        + " valid projections for this Card"
                    )

            try:
                proximity = int(proximity)
            except Exception as e:
                raise TypeError(
                    "The 'proximity' argument must be an integer value"
                ) from e

            try:
                limit = int(limit)
            except Exception as e:
                raise TypeError("The 'limit' argument must be an integer value") from e

        if limit == 0:
            return []

        neighbours = [
            tuple(range(p - proximity, p + proximity + 1))
            for j, p in enumerate(region)
            if p in self.projections[j]
        ]
        neighbours = list(itertools.product(*neighbours))

        res = []
        for nb in neighbours:
            if nb in self.regions:
                res.append(nb)

        if res:
            return res

        return self.neighbourhood(
            region, proximity=proximity + 1, limit=limit - 1, verify=False
        )

    # ------------------------------

    # def distance_regions(
    #     self,
    #     regions,
    #     features=None,
    #     distance_fn=None,
    #     return_closest=False,
    # ):
    #     return_closest = bool(return_closest)

    #     if distance_fn is not None:
    #         try:
    #             distance_fn = np.vectorize(
    #                 distance_fn, signature="(n),(n)->()"
    #             )
    #         except Exception as e:
    #             raise ValueError(
    #                 "The 'distance_fn' argument must be None, or a custom function"
    #                 + " that receives two 1D array-likes in the (n_features,) shape,"
    #                 + " and returns a scalar value for their distance"
    #             ) from e

    #     argregions, arginverse = self.unique_regions(
    #         regions=regions, features=features, return_inverse=True
    #     )

    #     miniregions = self.unique_regions(features=features)

    #     max_distance = (self._max_projection**2) * len(self.features)

    #     res_distances = np.zeros(shape=(len(argregions),), dtype=float)
    #     res_closest = []

    #     for i, r in enumerate(argregions):
    #         if r in miniregions:
    #             if return_closest:
    #                 res_closest.append(r)

    #         else:
    #             neighbours = self.neighbourhood(r, verify=False)

    #             if neighbours:
    #                 neighbours = np.array(neighbours)
    #                 r = np.array(r)

    #                 if distance_fn is None:
    #                     nb_distances = np.sum((neighbours - r) ** 2, axis=1)
    #                 else:
    #                     nb_distances = distance_fn(neighbours, r)
    #             else:
    #                 nb_distances = [max_distance]

    #             if return_closest:
    #                 nb_min = np.argmin(nb_distances)
    #                 res_distances[i] = nb_distances[nb_min]
    #                 res_closest.append(tuple(neighbours[nb_min].tolist()))
    #             else:
    #                 res_distances[i] = np.min(nb_distances)

    #     res_distances = np.sqrt(res_distances) / self._scaling
    #     res_distances = res_distances[arginverse]

    #     if return_closest:
    #         res_closest = [res_closest[i] for i in arginverse]
    #         return res_distances, res_closest

    #     return res_distances

    # # ------------------------------

    # def generate_permutated(
    #     self, quantity=1, realistic=True, return_list=True, return_by_tuple=False
    # ):
    #     try:
    #         quantity = int(quantity)
    #     except Exception as e:
    #         raise TypeError("The 'quantity' argument must be an integer value") from e

    #     if quantity < 1:
    #         raise ValueError("The 'quantity' argument must be 1 or higher")

    #     try:
    #         realistic = bool(realistic)
    #     except Exception as e:
    #         raise TypeError("The 'realistic' argument must be a boolean") from e

    #     temp = self.info[self.KEY_I_GRANULARITY] - 1
    #     genp = {j: {} for j in self.projections}

    #     if quantity == 1:
    #         for j, jpdict in self.projections.items():
    #             fround = self.features[j][self.KEY_F_TYPE] != self.VAL_F_TYPE_CONTINUOUS

    #             for p in jpdict:
    #                 if math.floor(math.log10(p)) == temp:

    #                     genp[j][p] = (
    #                         self.projections[j][p][self.KEY_P_BIN_MAX]
    #                         + self.projections[j][p][self.KEY_P_BIN_MIN]
    #                     ) / 2

    #                     if realistic:
    #                         if fround:
    #                             genp[j][p] = round(genp[j][p])

    #     else:
    #         splits = quantity + 1

    #         for j, jpdict in self.projections.items():
    #             fround = self.features[j][self.KEY_F_TYPE] != self.VAL_F_TYPE_CONTINUOUS

    #             for p in jpdict:
    #                 if math.floor(math.log10(p)) == temp:

    #                     step = (
    #                         self.projections[j][p][self.KEY_P_BIN_MAX]
    #                         - self.projections[j][p][self.KEY_P_BIN_MIN]
    #                     ) / (splits)

    #                     prevp = self.projections[j][p][self.KEY_P_BIN_MIN]

    #                     parray = np.empty(shape=(quantity,), dtype=float)

    #                     for i in range(quantity):
    #                         parray[i] = prevp + step
    #                         prevp = parray[i]

    #                     if realistic:
    #                         if fround:
    #                             parray = np.round(parray)

    #                     genp[j][p] = parray

    #     regions = self.permutate()
    #     res = []

    #     if quantity == 1:
    #         if return_by_tuple:
    #             for r in regions:
    #                 res.append(tuple(genp[j][p] for j, p in enumerate(r)))

    #         else:
    #             for r in regions:
    #                 res.append([genp[j][p] for j, p in enumerate(r)])

    #     else:
    #         if return_by_tuple:
    #             for r in regions:
    #                 Xiter = np.nditer(tuple(genp[j][p] for j, p in enumerate(r)))

    #                 for tup in Xiter:
    #                     res.append(tuple(p.item() for p in tup))

    #         else:
    #             for r in regions:
    #                 Xiter = np.nditer(tuple(genp[j][p] for j, p in enumerate(r)))

    #                 for tup in Xiter:
    #                     res.append([p.item() for p in tup])

    #     return res

    # ------------------------------

    def __prepare_info(self, granularity, name, prevgranularity=None, prevname=None):
        if name is None:
            if prevname is None:
                name = self.CONFIG_I_NAME_DEFAULT
            else:
                name = prevname

        self.info[self.KEY_I_NAME] = name[: self.CONFIG_I_NAME_LENGTH]

        if granularity is None:
            if prevgranularity is None:
                granularity = self.CONFIG_I_GRANULARITY_DEFAULT
            else:
                granularity = prevgranularity

        if granularity < 1 or granularity > 8:
            raise ValueError(
                "The 'granularity' argument must be a value from 1 up to 8"
                + ", representing codes from 1 digit [1, 9] up to 8 digits [11111111, 99999999]"
            )

        if prevgranularity is None or prevgranularity == granularity:
            self._downscaling = 1

        else:
            if prevgranularity < 1 or prevgranularity > 8:
                raise ValueError(
                    "The previous 'granularity' is not accepted"
                    + ", as it must be a value from 1 up to 8"
                )
            if prevgranularity < granularity:
                raise ValueError(
                    "The new 'granularity' cannot be higher than the previous granularity"
                    + ", as it must be a value from 1 up to the previous"
                )

            self._downscaling = 10 ** (prevgranularity - granularity)

        self._scaling = 10**granularity

        self.info[self.KEY_I_GRANULARITY] = granularity

        self.info[self.KEY_I_STORE_DTYPE] = (
            "int8" if granularity <= 2 else "int16" if granularity <= 4 else "int32"
        )

        self.info[self.KEY_I_SAFE_DTYPE] = (
            "int8"
            if granularity == 1
            else (
                "int16"
                if granularity == 2
                else "int32" if granularity <= 4 else "int64"
            )
        )

        self._min_projection = int(str(self.BIN_1) * self.info[self.KEY_I_GRANULARITY])
        self._max_projection = int(str(self.BIN_9) * self.info[self.KEY_I_GRANULARITY])

        self._center_projection = int(
            str(self.BIN_5) * self.info[self.KEY_I_GRANULARITY]
        )

    # ------------------------------

    def __prepare_input(self, X):
        ## Identify how to access the columns of 'X'
        if isinstance(X, np.ndarray):
            # By index with known shape
            byindex = True
            shape = X.shape

        else:
            try:
                farray = X[:, 0]
                byindex = True
                try:
                    # By index with known shape
                    shape = X.shape
                except Exception:
                    # By index without known shape
                    shape = None

            except Exception:
                try:
                    # By function call
                    farray = X(0)
                    byindex = False
                    shape = None

                except Exception:
                    raise TypeError(
                        "The array-like provided in 'X' cannot be accessed by slicing"
                        + ". Please provide a 2D array-like in the (n_rows, n_columns) shape"
                        + ". Alternatively, you can replace 'X' with a callable function to access columns"
                        + " like 'X[:,0], X[:,1], ..., X[:,n_columns]' or 'X(0), X(1), ..., X(n_columns)'"
                    )

        ## Prepare list of feature arrays according to the columns of 'X'
        if byindex and isinstance(shape, (tuple, list)):
            # By index with known shape
            if len(shape) != 2:
                raise ValueError(
                    "The array-like provided in 'X' must have 2 dimensions"
                    + " in the (n_rows, n_columns) shape"
                )

            nrows = int(shape[0])
            ncols = int(shape[1])

            try:
                Xbycols = [
                    np.nan_to_num(np.array(X[:, j], copy=None, ndmin=1), copy=None)
                    for j in range(ncols)
                ]
            except Exception:
                raise TypeError(
                    "The array-like provided in 'X' cannot be accessed by slicing"
                    + ". Please provide a 2D array-like in the (n_rows, n_columns) shape"
                    + ". Alternatively, you can replace 'X' with a callable function to access columns"
                    + " like 'X[:,0], X[:,1], ..., X[:,n_columns]' or 'X(0), X(1), ..., X(n_columns)'"
                )

        else:
            # By index without known shape, or by function call
            j = 0
            more = True
            nrows = None
            Xbycols = []

            while more:
                try:
                    farray = np.nan_to_num(
                        np.array(farray, copy=None, ndmin=1), copy=None
                    )
                    new_nrows = farray.shape[0]
                except Exception:
                    raise TypeError(
                        f"The 'X' argument contains invalid data in feature {j}"
                    )

                if nrows is None:
                    nrows = new_nrows

                elif new_nrows != nrows:
                    raise ValueError(
                        "The 'X' argument must always provide the same number of rows for every column"
                    )

                Xbycols.append(farray)
                j += 1

                if byindex:
                    try:
                        farray = X[:, j]
                    except Exception:
                        more = False

                else:
                    try:
                        farray = X(j)
                    except Exception:
                        more = False

            ncols = len(Xbycols)

        ## Validate size of X
        if nrows == 0:
            raise TypeError(
                "The 'X' argument must be a 2D array-like in the (n_rows, n_columns) shape,"
                + " where n_rows is at least 1"
            )

        if ncols == 0:
            raise TypeError(
                "The 'X' argument must be a 2D array-like in the (n_rows, n_columns) shape,"
                + " where n_columns is at least 1"
            )

        return Xbycols, nrows, ncols

    # ------------------------------

    def __prepare_features(self, Xbycols, ncols, fnames, fdtypes):
        ## Setup 'features' dictionary
        if fnames is None:
            # With default feature name
            self.features = {
                j: {
                    self.KEY_F_NAME: f"{self.CONFIG_F_NAME_DEFAULT}{str(j)}"[
                        : self.CONFIG_F_NAME_LENGTH
                    ]
                }
                for j in range(ncols)
            }

        else:
            # With provided feature names
            if len(fnames) != ncols:
                raise ValueError(
                    "The 'fnames' argument must be an array-like"
                    + " of feature names in the (n_features, ) shape,"
                    + " where n_features matches the 'X' argument"
                )

            self.features = {
                j: {self.KEY_F_NAME: item[: self.CONFIG_F_NAME_LENGTH]}
                for j, item in enumerate(fnames)
            }

        # ------------------------------

        ## Add dtypes to 'features' dictionary
        if fdtypes is None:
            # With inferred numpy dtypes
            for j in range(ncols):
                dtype = Xbycols[j].dtype

                if np.issubdtype(dtype, np.inexact):
                    # Inferred dtype was floating point
                    if np.all(np.mod(Xbycols[j], 1) == 0):
                        # But data is integer
                        Xbycols[j] = Xbycols[j].astype(int)
                        self.features[j][self.KEY_F_TYPE] = self.VAL_F_TYPE_DISCRETE

                    else:
                        # And data is floating point
                        self.features[j][self.KEY_F_TYPE] = self.VAL_F_TYPE_CONTINUOUS

                elif np.issubdtype(dtype, np.integer):
                    # Inferred dtype was integer
                    self.features[j][self.KEY_F_TYPE] = self.VAL_F_TYPE_DISCRETE

                else:
                    raise ValueError(
                        f"The 'X' argument contains an invalid numpy dtype in feature {j}"
                    )

                min_dtype = np.min_scalar_type(Xbycols[j])

                if min_dtype != dtype:
                    # Technical dtype can be optimized in X
                    Xbycols[j] = Xbycols[j].astype(min_dtype)
                    dtype = min_dtype

                self.features[j][self.KEY_F_DTYPE] = dtype.name
                self.features[j][self.KEY_F_INIT] = self.VAL_F_INIT_INFERRED

        else:
            # With provided numpy dtypes
            if len(fdtypes) != ncols:
                raise ValueError(
                    "The 'fdtypes' argument must be an array-like of numpy dtypes"
                    + "  in the (n_features, ) shape, where n_features matches the 'X' argument"
                )

            for j, item in enumerate(fdtypes):
                if np.issubdtype(item, np.inexact):
                    # Provided dtype was floating point
                    self.features[j][self.KEY_F_TYPE] = self.VAL_F_TYPE_CONTINUOUS

                elif np.issubdtype(item, np.integer):
                    # Provided dtype was integer
                    self.features[j][self.KEY_F_TYPE] = self.VAL_F_TYPE_DISCRETE

                else:
                    raise ValueError(
                        "The 'fdtypes' argument contains invalid numpy dtypes for a Card"
                    )

                item = np.dtype(item)

                if item != Xbycols[j].dtype:
                    # Provided dtype was different from X
                    try:
                        Xbycols[j] = Xbycols[j].astype(item)
                    except Exception as e:
                        raise ValueError(
                            "The 'fdtypes' argument contains numpy dtypes incompatible with the data of the 'X' argument"
                        ) from e

                self.features[j][self.KEY_F_DTYPE] = item.name
                self.features[j][self.KEY_F_INIT] = self.VAL_F_INIT_CONFIGURED

    # ------------------------------

    def __init_from_dict(
        self,
        X_info,
        X_features,
        X_projections,
        X_regions,
        granularity,
        name,
        fnames,
        fdtypes,
        keep_base,
        X_base,
    ):

        self.__prepare_info(
            granularity,
            name,
            X_info[self.KEY_I_GRANULARITY],
            X_info[self.KEY_I_NAME],
        )

        # ------------------------------

        if fnames is None:
            self.features = {
                j: {
                    self.KEY_F_NAME: X_features[j][self.KEY_F_NAME][
                        : self.CONFIG_F_NAME_LENGTH
                    ]
                }
                for j in range(len(X_features))
            }

        else:
            if len(fnames) != len(X_features):
                raise ValueError(
                    "The 'fnames' argument must be an array-like"
                    + " of feature names in the (n_features, ) shape,"
                    + " where n_features matches the provided Card"
                )

            self.features = {
                j: {self.KEY_F_NAME: item[: self.CONFIG_F_NAME_LENGTH]}
                for j, item in enumerate(fnames)
            }

        if fdtypes is None:
            for j, jdict in X_features.items():
                self.features[j][self.KEY_F_TYPE] = str(jdict[self.KEY_F_TYPE])
                self.features[j][self.KEY_F_DTYPE] = np.dtype(
                    jdict[self.KEY_F_DTYPE]
                ).name
                self.features[j][self.KEY_F_INIT] = str(jdict[self.KEY_F_INIT])

        else:
            if len(fdtypes) != len(X_features):
                raise ValueError(
                    "The 'fdtypes' argument must be an array-like of numpy dtypes"
                    + "  in the (n_features, ) shape, where n_features matches the provided Card"
                )

            for j, item in enumerate(fdtypes):
                item = np.dtype(item)

                if np.issubdtype(item, np.inexact):
                    # Provided dtype was floating point
                    self.features[j][self.KEY_F_TYPE] = self.VAL_F_TYPE_CONTINUOUS

                elif np.issubdtype(item, np.integer):
                    # Provided dtype was integer
                    self.features[j][self.KEY_F_TYPE] = self.VAL_F_TYPE_DISCRETE

                else:
                    raise ValueError(
                        "The 'fdtypes' argument contains invalid numpy dtypes for a Card"
                    )

                self.features[j][self.KEY_F_DTYPE] = item.name
                self.features[j][self.KEY_F_INIT] = self.VAL_F_INIT_CONFIGURED

        self.info[self.KEY_I_COUNT_F] = int(X_info[self.KEY_I_COUNT_F])

        # ------------------------------

        if self._downscaling == 1:
            # Without downscaling

            self.projections = {
                j: {
                    p: {
                        self.KEY_P_BIN_MIN: float(pdict[self.KEY_P_BIN_MIN]),
                        self.KEY_P_BIN_MAX: float(pdict[self.KEY_P_BIN_MAX]),
                        self.KEY_P_COUNT_X: int(pdict[self.KEY_P_COUNT_X]),
                        self.KEY_P_COUNT_R: int(pdict[self.KEY_P_COUNT_R]),
                    }
                    for p, pdict in jpdict.items()
                }
                for j, jpdict in X_projections.items()
            }

            self.info[self.KEY_I_COUNT_P] = int(X_info[self.KEY_I_COUNT_P])

            for j in self.features:

                self.features[j][self.KEY_F_COUNT_P] = int(
                    X_features[j][self.KEY_F_COUNT_P]
                )
                self.features[j][self.KEY_F_MIN_P] = int(
                    X_features[j][self.KEY_F_MIN_P]
                )
                self.features[j][self.KEY_F_MAX_P] = int(
                    X_features[j][self.KEY_F_MAX_P]
                )

            self.regions = {
                r: {
                    self.KEY_R_COUNT_X: int(rdict[self.KEY_R_COUNT_X]),
                }
                for r, rdict in X_regions.items()
            }

            self.info[self.KEY_I_COUNT_R] = int(X_info[self.KEY_I_COUNT_R])

        else:
            # With downscaling

            self.projections = {
                j: {
                    p: {
                        self.KEY_P_BIN_MIN: float(pdict[self.KEY_P_BIN_MIN]),
                        self.KEY_P_BIN_MAX: float(pdict[self.KEY_P_BIN_MAX]),
                        self.KEY_P_COUNT_X: int(pdict[self.KEY_P_COUNT_X]),
                        self.KEY_P_COUNT_R: 0,
                    }
                    for p, pdict in jpdict.items()
                    if p <= self._max_projection
                }
                for j, jpdict in X_projections.items()
            }

            self.info[self.KEY_I_COUNT_P] = 0

            for j, jdict in self.features.items():

                lenjp = len(self.projections[j])
                jdict[self.KEY_F_COUNT_P] = lenjp
                self.info[self.KEY_I_COUNT_P] += lenjp

                jdict[self.KEY_F_MIN_P] = int(
                    X_features[j][self.KEY_F_MIN_P] / self._downscaling
                )
                jdict[self.KEY_F_MAX_P] = int(
                    X_features[j][self.KEY_F_MAX_P] / self._downscaling
                )

            self.regions = {}

            for r, rdict in X_regions.items():
                rnew = tuple(int(p / self._downscaling) for p in r)

                if rnew in self.regions:
                    self.regions[rnew][self.KEY_R_COUNT_X] += int(
                        rdict[self.KEY_R_COUNT_X]
                    )

                else:
                    self.regions[rnew] = {
                        self.KEY_R_COUNT_X: int(rdict[self.KEY_R_COUNT_X]),
                    }

                    for j, p in enumerate(rnew):
                        while p != 0:
                            self.projections[j][p][self.KEY_P_COUNT_R] += 1
                            p = p // 10

            self.info[self.KEY_I_COUNT_R] = len(self.regions)

        # ------------------------------

        self.info[self.KEY_I_COUNT_X] = int(X_info[self.KEY_I_COUNT_X])

        # ------------------------------

        if keep_base:

            if X_base is None:
                self.base = {
                    "info": X_info,
                    "features": X_features,
                    "projections": X_projections,
                    "regions": X_regions,
                }

            elif isinstance(X_base, dict):
                self.base = {
                    "info": X_base["info"],
                    "features": X_base["features"],
                    "projections": X_base["projections"],
                    "regions": X_base["regions"],
                }

            elif isinstance(X_base, list):
                if self._downscaling == 1:
                    self.base = [r for r in X_base]

                else:
                    self.base = [
                        tuple(int(p / self._downscaling) for p in r) for r in X_base
                    ]

    # ------------------------------

    def __init_from_input(
        self,
        X,
        granularity,
        name,
        fnames,
        fdtypes,
        keep_base,
    ):

        self.__prepare_info(granularity, name)

        Xbycols, nrows, ncols = self.__prepare_input(X)

        self.__prepare_features(Xbycols, ncols, fnames, fdtypes)

        # ------------------------------

        self.info[self.KEY_I_COUNT_F] = ncols
        self.info[self.KEY_I_COUNT_P] = 0

        # ------------------------------

        self.projections = {j: {} for j in range(self.info[self.KEY_I_COUNT_F])}

        Xconverted = []

        if self.n_jobs:
            from joblib import Parallel, delayed, parallel_backend

            with parallel_backend("loky"):
                results = Parallel(n_jobs=self.n_jobs)(
                    delayed(analyze_feature)(
                        farray,
                        self.info[self.KEY_I_GRANULARITY],
                        self.info[self.KEY_I_STORE_DTYPE],
                    )
                    for farray in Xbycols
                )

                for j, (result1, result2) in enumerate(results):
                    Xconverted.append(result1)
                    self.projections[j] = result2

        else:
            for j, farray in enumerate(Xbycols):
                results = analyze_feature(
                    farray,
                    self.info[self.KEY_I_GRANULARITY],
                    self.info[self.KEY_I_STORE_DTYPE],
                )

                Xconverted.append(results[0])
                self.projections[j] = results[1]

        for j, farray in enumerate(Xbycols):
            ptup = tuple(self.projections[j].keys())

            # Fast way to obtain 'projection_min' and 'projection_max'
            # Using standard Python dicts, which are insertion ordered
            pmin = -1
            for p in ptup:
                if p // 10 > pmin // 10:
                    pmin = p
                else:
                    break

            lenjp = len(ptup)
            self.features[j][self.KEY_F_COUNT_P] = lenjp
            self.info[self.KEY_I_COUNT_P] += lenjp

            self.features[j][self.KEY_F_MIN_P] = pmin
            self.features[j][self.KEY_F_MAX_P] = ptup[-1]

        # ------------------------------

        self.regions = {}

        if keep_base:
            self.base = []

        Xiter = np.nditer(tuple(Xconverted))

        for tup in Xiter:
            tup = tuple(p.item() for p in tup)

            if keep_base:
                self.base.append(tup)

            if tup in self.regions:
                self.regions[tup][self.KEY_R_COUNT_X] += 1

            else:
                self.regions[tup] = {self.KEY_R_COUNT_X: 1}

                for j, p in enumerate(tup):
                    while p != 0:
                        self.projections[j][p][self.KEY_P_COUNT_R] += 1
                        p = p // 10

        self.info[self.KEY_I_COUNT_R] = len(self.regions)

        # ------------------------------

        self.info[self.KEY_I_COUNT_X] = (
            len(self.base)
            if keep_base
            else sum(len(rdict[self.KEY_R_COUNT_X]) for rdict in self.regions.values())
        )

    # ------------------------------

    def __convert_feature(self, farray, j):
        # Prepare recursive function
        new_farray = np.zeros(farray.shape, dtype=self.info[self.KEY_I_STORE_DTYPE])
        use_mask = False

        mask_lower = (
            farray
            < self.projections[j][self.features[j][self.KEY_F_MIN_P]][
                self.KEY_P_BIN_MIN
            ]
        )

        mask_higher = (
            farray
            > self.projections[j][self.features[j][self.KEY_F_MAX_P]][
                self.KEY_P_BIN_MAX
            ]
        )

        # Adjust values lower than known feature minimum
        if mask_lower.any():
            new_farray[mask_lower] = self._min_projection
            use_mask = True

        # Adjust values higher than known feature maximum
        if mask_higher.any():
            new_farray[mask_higher] = self._max_projection
            use_mask = True

        if use_mask:
            mask_final = ~(mask_lower | mask_higher)

            new_farray[mask_final] = self.__convert_recursive(
                new_farray[mask_final],
                farray[mask_final],
                self.projections[j],
                self.info[self.KEY_I_GRANULARITY],
                0,
            )
            return new_farray

        else:
            return self.__convert_recursive(
                new_farray,
                farray,
                self.projections[j],
                self.info[self.KEY_I_GRANULARITY],
                0,
            )

    # ------------------------------

    def __convert_recursive(
        self,
        new_farray,
        farray,
        jpdict,
        level,
        prevcode,
    ):
        # Prepare current granularity level
        # totalmask = np.ones(farray.shape[0], dtype=bool)
        level -= 1
        prevcode *= 10
        # tempcode = prevcode * 10

        for c in self.BINS_DESC:
            code = prevcode + c
            # code = tempcode + c

            if code in jpdict:
                mask = (farray >= jpdict[code][self.KEY_P_BIN_MIN]) & (
                    farray <= jpdict[code][self.KEY_P_BIN_MAX]
                )

                if mask.any():
                    # totalmask = totalmask & ~mask

                    # Primary stopping condition:
                    # Found complete code at maximum granularity level
                    if level == 0:
                        new_farray[mask] = code

                    else:
                        new_farray[mask] = self.__convert_recursive(
                            new_farray[mask],
                            farray[mask],
                            jpdict,
                            level,
                            code,
                        )

        # # Secondary stopping condition:
        # # Current subarray cannot be split any further
        # if totalmask.any():
        #     new_farray[totalmask] = prevcode

        return new_farray


# ------------------------------


def analyze_feature(farray, granularity, dtype):
    # Prepare recursive function
    minmin = float(farray.min().item())

    jpdict = {}

    converted = analyze_recursive(
        np.zeros(farray.shape, dtype=dtype),
        farray,
        jpdict,
        minmin,
        minmin,
        float(farray.max().item()),
        granularity,
        0,
    )

    return converted, jpdict


# ------------------------------


def analyze_recursive(
    new_farray,
    farray,
    jpdict,
    minmin,
    fmin,
    fmax,
    level,
    prevcode,
):
    # Prepare current granularity level
    level -= 1
    prevcode *= 10

    # Compute mean and population standard deviation of current subarray
    fmean = farray.mean().item()
    fstd = farray.std(mean=fmean, ddof=0).item()
    f0half = fstd / 2
    f1half = fstd + f0half
    f2half = fstd + f1half
    f3half = fstd + f2half

    minus0half = fmean - f0half
    # if discrete:
    #     minus0half = math.floor(minus0half)

    if minus0half > fmin and minus0half != fmax:
        minus1half = fmean - f1half
        # if discrete:
        #     minus1half = math.floor(minus1half)

        if minus1half > fmin and minus1half != minus0half:
            minus2half = fmean - f2half
            # if discrete:
            #     minus2half = math.floor(minus2half)

            if minus2half > fmin and minus2half != minus1half:
                minus3half = fmean - f3half
                # if discrete:
                #     minus3half = math.floor(minus3half)

                if minus3half > fmin and minus3half != minus2half:

                    code = prevcode + Card.BIN_1
                    mask = (
                        (farray > fmin) & (farray <= minus3half)
                        if fmin != minmin
                        else (farray >= fmin) & (farray <= minus3half)
                    )

                    # Analyze branch of code C1
                    if mask.any():
                        mmfarray = farray[mask]

                        jpdict[code] = {
                            Card.KEY_P_BIN_MIN: fmin,
                            Card.KEY_P_BIN_MAX: minus3half,
                            Card.KEY_P_COUNT_X: np.count_nonzero(mask).item(),
                            Card.KEY_P_COUNT_R: 0,
                        }

                        # Secondary stopping condition:
                        # Reached maximum granularity level
                        if level == 0:
                            new_farray[mask] = code

                        else:
                            new_farray[mask] = analyze_recursive(
                                new_farray[mask],
                                mmfarray,
                                jpdict,
                                minmin,
                                fmin,
                                minus3half,
                                level,
                                code,
                            )

                else:
                    minus3half = fmin

                code = prevcode + Card.BIN_2
                mask = (
                    (farray > minus3half) & (farray <= minus2half)
                    if minus3half != minmin
                    else (farray >= minus3half) & (farray <= minus2half)
                )

                # Analyze branch of code C2
                if mask.any():
                    mmfarray = farray[mask]

                    jpdict[code] = {
                        Card.KEY_P_BIN_MIN: minus3half,
                        Card.KEY_P_BIN_MAX: minus2half,
                        Card.KEY_P_COUNT_X: np.count_nonzero(mask).item(),
                        Card.KEY_P_COUNT_R: 0,
                    }

                    # Secondary stopping condition:
                    # Reached maximum granularity level
                    if level == 0:
                        new_farray[mask] = code

                    else:
                        new_farray[mask] = analyze_recursive(
                            new_farray[mask],
                            mmfarray,
                            jpdict,
                            minmin,
                            minus3half,
                            minus2half,
                            level,
                            code,
                        )

            else:
                minus2half = fmin

            code = prevcode + Card.BIN_3
            mask = (
                (farray > minus2half) & (farray <= minus1half)
                if minus2half != minmin
                else (farray >= minus2half) & (farray <= minus1half)
            )

            # Analyze branch of code C3
            if mask.any():
                mmfarray = farray[mask]

                jpdict[code] = {
                    Card.KEY_P_BIN_MIN: minus2half,
                    Card.KEY_P_BIN_MAX: minus1half,
                    Card.KEY_P_COUNT_X: np.count_nonzero(mask).item(),
                    Card.KEY_P_COUNT_R: 0,
                }

                # Secondary stopping condition:
                # Reached maximum granularity level
                if level == 0:
                    new_farray[mask] = code

                else:
                    new_farray[mask] = analyze_recursive(
                        new_farray[mask],
                        mmfarray,
                        jpdict,
                        minmin,
                        minus2half,
                        minus1half,
                        level,
                        code,
                    )

        else:
            minus1half = fmin

        code = prevcode + Card.BIN_4
        mask = (
            (farray > minus1half) & (farray <= minus0half)
            if minus1half != minmin
            else (farray >= minus1half) & (farray <= minus0half)
        )

        # Analyze branch of code C4
        if mask.any():
            mmfarray = farray[mask]

            jpdict[code] = {
                Card.KEY_P_BIN_MIN: minus1half,
                Card.KEY_P_BIN_MAX: minus0half,
                Card.KEY_P_COUNT_X: np.count_nonzero(mask).item(),
                Card.KEY_P_COUNT_R: 0,
            }

            # Secondary stopping condition:
            # Reached maximum granularity level
            if level == 0:
                new_farray[mask] = code

            else:
                new_farray[mask] = analyze_recursive(
                    new_farray[mask],
                    mmfarray,
                    jpdict,
                    minmin,
                    minus1half,
                    minus0half,
                    level,
                    code,
                )

    else:
        minus0half = fmin

    plus0half = fmean + f0half
    # if discrete:
    #     plus0half = math.ceil(plus0half)

    if plus0half > fmax or plus0half == minus0half:
        plus0half = fmax

    code = prevcode + Card.BIN_5
    mask = (
        (farray > minus0half) & (farray <= plus0half)
        if minus0half != minmin
        else (farray >= minus0half) & (farray <= plus0half)
    )

    # Analyze branch of code C5 (center code)
    if mask.any():
        mmfarray = farray[mask]

        jpdict[code] = {
            Card.KEY_P_BIN_MIN: minus0half,
            Card.KEY_P_BIN_MAX: plus0half,
            Card.KEY_P_COUNT_X: np.count_nonzero(mask).item(),
            Card.KEY_P_COUNT_R: 0,
        }

        # Primary stopping condition:
        # Current subarray cannot be split any further
        # Remaining granularity levels will only have code C5 (center code)
        if mask.all():
            if level != 0:
                prevcode = code
                for _ in range(level):
                    code = code * 10 + Card.BIN_5
                    jpdict[code] = jpdict[prevcode]

            new_farray[:] = code
            return new_farray

        # Secondary stopping condition:
        # Reached maximum granularity level
        if level == 0:
            new_farray[mask] = code

        else:
            new_farray[mask] = analyze_recursive(
                new_farray[mask],
                mmfarray,
                jpdict,
                minmin,
                minus0half,
                plus0half,
                level,
                code,
            )

    if plus0half < fmax:
        plus1half = fmean + f1half
        # if discrete:
        #     plus1half = math.ceil(plus1half)

        if plus1half > fmax or plus1half == plus0half:
            plus1half = fmax

        code = prevcode + Card.BIN_6
        mask = (farray > plus0half) & (farray <= plus1half)

        # Analyze branch of code C6
        if mask.any():
            mmfarray = farray[mask]

            jpdict[code] = {
                Card.KEY_P_BIN_MIN: plus0half,
                Card.KEY_P_BIN_MAX: plus1half,
                Card.KEY_P_COUNT_X: np.count_nonzero(mask).item(),
                Card.KEY_P_COUNT_R: 0,
            }

            # Secondary stopping condition:
            # Reached maximum granularity level
            if level == 0:
                new_farray[mask] = code

            else:
                new_farray[mask] = analyze_recursive(
                    new_farray[mask],
                    mmfarray,
                    jpdict,
                    minmin,
                    plus0half,
                    plus1half,
                    level,
                    code,
                )

        if plus1half < fmax:
            plus2half = fmean + f2half
            # if discrete:
            #     plus2half = math.ceil(plus2half)

            if plus2half > fmax or plus2half == plus1half:
                plus2half = fmax

            code = prevcode + Card.BIN_7
            mask = (farray > plus1half) & (farray <= plus2half)

            # Analyze branch of code C7
            if mask.any():
                mmfarray = farray[mask]

                jpdict[code] = {
                    Card.KEY_P_BIN_MIN: plus1half,
                    Card.KEY_P_BIN_MAX: plus2half,
                    Card.KEY_P_COUNT_X: np.count_nonzero(mask).item(),
                    Card.KEY_P_COUNT_R: 0,
                }

                # Secondary stopping condition:
                # Reached maximum granularity level
                if level == 0:
                    new_farray[mask] = code

                else:
                    new_farray[mask] = analyze_recursive(
                        new_farray[mask],
                        mmfarray,
                        jpdict,
                        minmin,
                        plus1half,
                        plus2half,
                        level,
                        code,
                    )

            if plus2half < fmax:
                plus3half = fmean + f3half
                # if discrete:
                #     plus3half = math.ceil(plus3half)

                if plus3half > fmax or plus3half == plus2half:
                    plus3half = fmax

                code = prevcode + Card.BIN_8
                mask = (farray > plus2half) & (farray <= plus3half)

                # Analyze branch of code C8
                if mask.any():
                    mmfarray = farray[mask]

                    jpdict[code] = {
                        Card.KEY_P_BIN_MIN: plus2half,
                        Card.KEY_P_BIN_MAX: plus3half,
                        Card.KEY_P_COUNT_X: np.count_nonzero(mask).item(),
                        Card.KEY_P_COUNT_R: 0,
                    }

                    # Secondary stopping condition:
                    # Reached maximum granularity level
                    if level == 0:
                        new_farray[mask] = code

                    else:
                        new_farray[mask] = analyze_recursive(
                            new_farray[mask],
                            mmfarray,
                            jpdict,
                            minmin,
                            plus2half,
                            plus3half,
                            level,
                            code,
                        )

                if plus3half < fmax:

                    code = prevcode + Card.BIN_9
                    mask = (farray > plus3half) & (farray <= fmax)

                    # Analyze branch of code C9
                    if mask.any():
                        mmfarray = farray[mask]

                        jpdict[code] = {
                            Card.KEY_P_BIN_MIN: plus3half,
                            Card.KEY_P_BIN_MAX: fmax,
                            Card.KEY_P_COUNT_X: np.count_nonzero(mask).item(),
                            Card.KEY_P_COUNT_R: 0,
                        }

                        # Secondary stopping condition:
                        # Reached maximum granularity level
                        if level == 0:
                            new_farray[mask] = code

                        else:
                            new_farray[mask] = analyze_recursive(
                                new_farray[mask],
                                mmfarray,
                                jpdict,
                                minmin,
                                plus3half,
                                fmax,
                                level,
                                code,
                            )

    return new_farray


# ------------------------------
