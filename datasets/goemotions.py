# coding=utf-8
# Copyright 2020 The TensorFlow Datasets Authors and the HuggingFace Datasets Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Lint as: python3
"""AG News topic classification dataset."""

import csv
import os

import datasets
import pandas as pd

# from datasets.tasks import TextClassification


# TODO: Add BibTeX citation
# Find for instance the citation on arxiv or on the dataset repo/website
_CITATION = """\
@InProceedings{}
"""

# TODO: Add description of the dataset here
# You can copy an official description
_DESCRIPTION = """\
This new dataset is designed to solve this great NLP task and is crafted with a lot of care.
"""

# TODO: Add a link to an official homepage for the dataset here
_HOMEPAGE = ""

# TODO: Add the licence for the dataset here if you can find it
_LICENSE = ""


# _TRAIN_DOWNLOAD_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
# _TEST_DOWNLOAD_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"


class GoEmotionsDataset(datasets.GeneratorBasedBuilder):
    """AG News topic classification dataset."""

    VERSION = datasets.Version("1.0.0")

    # You will be able to load one or the other configurations in the following list with
    # data = datasets.load_dataset('my_dataset', 'first_domain')
    # data = datasets.load_dataset('my_dataset', 'second_domain')
    # BUILDER_CONFIG_CLASS = MyBuilderConfig
    # BUILDER_CONFIGS = [
    #     datasets.BuilderConfig(name="default", version=VERSION, description="This part of my dataset covers a first domain"),
    #     # datasets.BuilderConfig(name="second_domain", version=VERSION, description="This part of my dataset covers a second domain"),
    # ]

    # DEFAULT_CONFIG_NAME = "default"  # It's not mandatory to have a default configuration. Just use one if it make sense.
    DEFAULT_CONFIG_NAME = "goemotions" # goemotions-v2
    LABEL2COUNT = {'neutral': 16021, 'admiration': 3384, 'gratitude': 2378, 'approval': 2367, 'amusement': 2046, 'annoyance': 1809, 'disapproval': 1809, 'love': 1760, 'curiosity': 1729, 'anger': 1265, 'optimism': 1087, 'confusion': 1057, 'joy': 1052, 'sadness': 1003, 'surprise': 902, 'disappointment': 888, 'caring': 831, 'realization': 749, 'disgust': 635, 'excitement': 619, 'fear': 553, 'desire': 497, 'remorse': 437, 'embarrassment': 246, 'nervousness': 105, 'relief': 103, 'pride': 67, 'grief': 47}


    def _info(self):
        print("## DEFAULT_CONFIG_NAME：", self.DEFAULT_CONFIG_NAME)
        print("## _info")
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "id": datasets.Value("string"),
                    # "scene_id": datasets.Value("string"),
                    "sentence1": datasets.Value("string"),
                    "sentence2": datasets.Value("string"),
                    "label": datasets.features.ClassLabel(num_classes=len(self.LABEL2COUNT), names=list(self.LABEL2COUNT.keys())),
                }
            ),
            # Homepage of the dataset for documentation
            homepage=_HOMEPAGE,
            # License for the dataset if available
            license=_LICENSE,
            # Citation for the dataset
            citation=_CITATION,
            # task_templates=[TextClassification(text_column="text", label_column="label")],

        )

    def _split_generators(self, dl_manager):
        print("## _split_generators")
        # train_path = dl_manager.download_and_extract(_TRAIN_DOWNLOAD_URL)
        # test_path = dl_manager.download_and_extract(_TEST_DOWNLOAD_URL)
        data_dir = os.path.join("./data/", self.DEFAULT_CONFIG_NAME)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "filepath": os.path.join(data_dir, "train.csv"),
                    "split": "train"
                }
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={
                    "filepath": os.path.join(data_dir, "dev.csv"),
                    "split": "dev"
                }
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={
                    "filepath": os.path.join(data_dir, "test.csv"),
                    "split": "test"
                }
            )
        ]

    def _generate_examples(self, filepath, split):
        print("## _generate_examples")
        """Generate AG News examples."""
        # with open(filepath, encoding="utf-8") as csv_file:
        #     csv_reader = csv.reader(
        #         csv_file, quotechar='"', delimiter=",", quoting=csv.QUOTE_ALL, skipinitialspace=True
        #     )
        #     for id_, row in enumerate(csv_reader):
        #         label, title, description = row
        #         # Original labels are [1, 2, 3, 4] ->
        #         #                   ['World', 'Sports', 'Business', 'Sci/Tech']
        #         # Re-map to [0, 1, 2, 3].
        #         label = int(label) - 1
        #         text = " ".join((title, description))
        #         yield id_, {"text": text, "label": label}

        # print("## split: {}, filepath: {}".format(split, filepath))
        # df = pd.read_csv(filepath)
        # # csv_reader = csv.reader(csv_file, delimiter=",")
        # for id_ in range(len(df)):
        #     print("###", split, id_)
        #     label = 0 if split == "test" else df['label'][id_]
        #     text = df['text'][id_]
        #     yield id_, {"label": str(label), "text": str(text)}

        # df = pd.read_csv(filepath)
        # for id_ in range(len(df)):
        #     if id_ < 3: print("{}_example_{}: \n{}".format(split, id_, df.iloc[id_, :]))
        #     uid, label, text = df["id"][id_], df["label"][id_], df["answer"][id_]
        #     yield id_, {"label": str(label), "text": str(text)}

        # ,id,scene_id,query,answer,label
        df = pd.read_csv(filepath)
        for id_ in range(len(df)):
            if id_ < 3: print("{}_example_{}: {}".format(split, id_, df.iloc[id_, :]))
            yield id_, {
                        "id": str(df["id"][id_]),
                        "label": str(df["label"][id_]),
                        "sentence1": str(df["sentence1"][id_]),
                        "sentence2": str(df["sentence2"][id_])
                        }



"""
train.tsv: drop data 7102, original / exist = 43410 / 36308
{'neutral': 12823, 'admiration': 2710, 'approval': 1873, 'gratitude': 1857, 'amusement': 1652, 'annoyance': 1451, 'love': 1427, 'disapproval': 1402, 'curiosity': 1389, 'anger': 1025, 'optimism': 861, 'confusion': 858, 'joy': 853, 'sadness': 817, 'surprise': 720, 'disappointment': 709, 'caring': 649, 'realization': 586, 'excitement': 510, 'disgust': 498, 'fear': 430, 'desire': 389, 'remorse': 353, 'embarrassment': 203, 'relief': 88, 'nervousness': 85, 'pride': 51, 'grief': 39}
{'neutral': 0.35317285446733504, 'admiration': 0.07463919797289853, 'approval': 0.05158642723366751, 'gratitude': 0.0511457530020932, 'amusement': 0.04549961441004737, 'annoyance': 0.03996364437589512, 'love': 0.03930263302853366, 'disapproval': 0.0386140795416988, 'curiosity': 0.03825603172854467, 'anger': 0.02823069296022915, 'optimism': 0.023713782086592486, 'confusion': 0.023631155668172303, 'joy': 0.02349344497080533, 'sadness': 0.022501927949763138, 'surprise': 0.019830340420843893, 'disappointment': 0.019527376886636555, 'caring': 0.017874848518232896, 'realization': 0.016139693731409055, 'excitement': 0.01404649113143109, 'disgust': 0.013715985457750358, 'fear': 0.011843119973559546, 'desire': 0.010713892255150381, 'remorse': 0.009722375234108186, 'embarrassment': 0.005591054313099041, 'relief': 0.002423708273658698, 'nervousness': 0.002341081855238515, 'pride': 0.001404649113143109, 'grief': 0.0010741434394623774}
count    36308.000000
mean        70.233089
std         38.181364
min          2.000000
25%         39.000000
50%         67.000000
75%         98.000000
max        796.000000
Name: len, dtype: float64
write done > /data/wlw/emo-2301/MT-DNN-0321-new/data/goemotions/train.csv 36308
***************************
dev.tsv: drop data 878, original / exist = 5426 / 4548
{'neutral': 1592, 'admiration': 326, 'gratitude': 261, 'approval': 258, 'disapproval': 212, 'amusement': 208, 'love': 173, 'annoyance': 164, 'curiosity': 164, 'optimism': 119, 'anger': 109, 'joy': 106, 'confusion': 102, 'caring': 96, 'surprise': 95, 'disappointment': 91, 'sadness': 84, 'realization': 74, 'disgust': 61, 'fear': 58, 'desire': 52, 'excitement': 52, 'remorse': 40, 'embarrassment': 20, 'pride': 9, 'relief': 8, 'nervousness': 8, 'grief': 6}
{'neutral': 0.3500439753737907, 'admiration': 0.07167985927880387, 'gratitude': 0.05738786279683377, 'approval': 0.05672823218997362, 'disapproval': 0.04661389621811785, 'amusement': 0.04573438874230431, 'love': 0.0380386983289358, 'annoyance': 0.03605980650835532, 'curiosity': 0.03605980650835532, 'optimism': 0.026165347405452948, 'anger': 0.023966578715919087, 'joy': 0.023306948109058926, 'confusion': 0.022427440633245383, 'caring': 0.021108179419525065, 'surprise': 0.02088830255057168, 'disappointment': 0.020008795074758137, 'sadness': 0.018469656992084433, 'realization': 0.016270888302550572, 'disgust': 0.013412489006156552, 'fear': 0.012752858399296393, 'desire': 0.011433597185576077, 'excitement': 0.011433597185576077, 'remorse': 0.008795074758135445, 'embarrassment': 0.0043975373790677225, 'pride': 0.001978891820580475, 'relief': 0.001759014951627089, 'nervousness': 0.001759014951627089, 'grief': 0.0013192612137203166}
count    4548.000000
mean       69.847625
std        38.076854
min         5.000000
25%        38.000000
50%        66.000000
75%        98.000000
max       188.000000
Name: len, dtype: float64
write done > /data/wlw/emo-2301/MT-DNN-0321-new/data/goemotions/dev.csv 4548
***************************
test.tsv: drop data 837, original / exist = 5427 / 4590
{'neutral': 1606, 'admiration': 348, 'gratitude': 260, 'approval': 236, 'disapproval': 195, 'annoyance': 194, 'amusement': 186, 'curiosity': 176, 'love': 160, 'anger': 131, 'optimism': 107, 'sadness': 102, 'confusion': 97, 'joy': 93, 'realization': 89, 'disappointment': 88, 'surprise': 87, 'caring': 86, 'disgust': 76, 'fear': 65, 'excitement': 57, 'desire': 56, 'remorse': 44, 'embarrassment': 23, 'nervousness': 12, 'relief': 7, 'pride': 7, 'grief': 2}
{'neutral': 0.3498910675381264, 'admiration': 0.07581699346405228, 'gratitude': 0.05664488017429194, 'approval': 0.0514161220043573, 'disapproval': 0.042483660130718956, 'annoyance': 0.04226579520697168, 'amusement': 0.040522875816993466, 'curiosity': 0.0383442265795207, 'love': 0.034858387799564274, 'anger': 0.028540305010893247, 'optimism': 0.023311546840958607, 'sadness': 0.022222222222222223, 'confusion': 0.02113289760348584, 'joy': 0.020261437908496733, 'realization': 0.019389978213507627, 'disappointment': 0.01917211328976035, 'surprise': 0.01895424836601307, 'caring': 0.018736383442265796, 'disgust': 0.016557734204793027, 'fear': 0.014161220043572984, 'excitement': 0.01241830065359477, 'desire': 0.012200435729847494, 'remorse': 0.009586056644880174, 'embarrassment': 0.005010893246187364, 'nervousness': 0.00261437908496732, 'relief': 0.0015250544662309367, 'pride': 0.0015250544662309367, 'grief': 0.00043572984749455336}
count    4590.000000
mean       69.670588
std        37.625826
min         6.000000
25%        38.000000
50%        66.000000
75%        98.000000
max       194.000000
Name: len, dtype: float64
write done > /data/wlw/emo-2301/MT-DNN-0321-new/data/goemotions/test.csv 4590
***************************
overall data stats
                 id
count  45446.000000
mean   17883.691282
std    13544.850830
min        0.000000
25%     4518.000000
50%    16245.500000
75%    29783.750000
max    43409.000000
dict_keys(['neutral', 'admiration', 'gratitude', 'approval', 'amusement', 'annoyance', 'disapproval', 'love', 'curiosity', 'anger', 'optimism', 'confusion', 'joy', 'sadness', 'surprise', 'disappointment', 'caring', 'realization', 'disgust', 'excitement', 'fear', 'desire', 'remorse', 'embarrassment', 'nervousness', 'relief', 'pride', 'grief'])
{'neutral': 16021, 'admiration': 3384, 'gratitude': 2378, 'approval': 2367, 'amusement': 2046, 'annoyance': 1809, 'disapproval': 1809, 'love': 1760, 'curiosity': 1729, 'anger': 1265, 'optimism': 1087, 'confusion': 1057, 'joy': 1052, 'sadness': 1003, 'surprise': 902, 'disappointment': 888, 'caring': 831, 'realization': 749, 'disgust': 635, 'excitement': 619, 'fear': 553, 'desire': 497, 'remorse': 437, 'embarrassment': 246, 'nervousness': 105, 'relief': 103, 'pride': 67, 'grief': 47}
{'neutral': 0.35252827531575937, 'admiration': 0.07446199885578489, 'gratitude': 0.05232583725740439, 'approval': 0.05208379175284954, 'amusement': 0.045020463847203276, 'annoyance': 0.039805483430885004, 'disapproval': 0.039805483430885004, 'love': 0.03872728072877701, 'curiosity': 0.03804515248866787, 'anger': 0.027835233023808477, 'optimism': 0.023918496677375348, 'confusion': 0.02325837257404392, 'joy': 0.02314835189015535, 'sadness': 0.022070149188047353, 'surprise': 0.01984773137349822, 'disappointment': 0.01953967345861022, 'caring': 0.01828543766228051, 'realization': 0.016481098446507945, 'disgust': 0.013972626853848523, 'excitement': 0.013620560665405096, 'fear': 0.012168287638075958, 'desire': 0.010936055978523963, 'remorse': 0.00961580777186111, 'embarrassment': 0.005413017647317696, 'nervousness': 0.002310434361659992, 'relief': 0.0022664260881045638, 'pride': 0.001474277164106852, 'grief': 0.0010341944285525678}
***************************

"""