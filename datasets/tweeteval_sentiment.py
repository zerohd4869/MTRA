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


class TweetevalSentiment_Dataset(datasets.GeneratorBasedBuilder):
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
    DEFAULT_CONFIG_NAME = "tweeteval_sentiment"
    # ['shame', 'disgust', 'sadness', 'anger', 'fear', 'joy', 'guilt']
    # LABEL2COUNT = {'card_payment_fee_charged': 227, 'direct_debit_payment_not_recognised': 222, 'balance_not_updated_after_cheque_or_cash_deposit': 221, 'wrong_amount_of_cash_received': 220, 'cash_withdrawal_charge': 217, 'transaction_charged_twice': 215, 'declined_cash_withdrawal': 213, 'transfer_fee_charged': 212, 'balance_not_updated_after_bank_transfer': 211, 'transfer_not_received_by_recipient': 211, 'request_refund': 209, 'card_payment_not_recognised': 208, 'card_payment_wrong_exchange_rate': 207, 'extra_charge_on_statement': 206, 'wrong_exchange_rate_for_cash_withdrawal': 203, 'Refund_not_showing_up': 202, 'reverted_card_payment?': 201, 'cash_withdrawal_not_recognised': 200, 'pending_card_payment': 199, 'activate_my_card': 199, 'cancel_transfer': 197, 'beneficiary_not_allowed': 196, 'declined_card_payment': 193, 'card_arrival': 193, 'pending_top_up': 189, 'pending_transfer': 188, 'top_up_reverted': 186, 'top_up_failed': 185, 'pending_cash_withdrawal': 183, 'card_linking': 179, 'failed_transfer': 177, 'visa_or_mastercard': 175, 'declined_transfer': 173, 'card_about_to_expire': 169, 'supported_cards_and_currencies': 169, 'getting_spare_card': 169, 'country_support': 169, 'transfer_timing': 168, 'automatic_top_up': 167, 'verify_top_up': 166, 'fiat_currency_support': 166, 'apple_pay_or_google_pay': 166, 'change_pin': 162, 'edit_personal_details': 161, 'lost_or_stolen_phone': 161, 'disposable_card_limits': 161, 'exchange_charge': 161, 'why_verify_identity': 161, 'order_physical_card': 160, 'exchange_via_app': 158, 'pin_blocked': 155, 'top_up_by_card_charge': 154, 'top_up_by_cash_or_cheque': 154, 'verify_source_of_funds': 153, 'transfer_into_account': 153, 'card_delivery_estimate': 152, 'exchange_rate': 152, 'card_not_working': 152, 'top_up_by_bank_transfer_charge': 151, 'age_limit': 150, 'terminate_account': 148, 'get_physical_card': 146, 'passcode_forgotten': 145, 'verify_my_identity': 144, 'topping_up_by_card': 143, 'unable_to_verify_identity': 142, 'getting_virtual_card': 138, 'top_up_limits': 137, 'get_disposable_virtual_card': 137, 'receiving_money': 135, 'atm_support': 127, 'compromised_card': 126, 'lost_or_stolen_card': 122, 'card_swallowed': 101, 'card_acceptance': 99, 'virtual_card_not_working': 81, 'contactless_not_working': 75}
    LABEL2COUNT = {'neutral': 27479, 'positive': 21043, 'negative': 11377}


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
        # df = pd.read_csv(filepath)
        df = pd.read_csv(filepath)
        for id_ in range(len(df)):
            if id_ < 3: print("{}_example_{}: {}".format(split, id_, df.iloc[id_, :]))
            yield id_, {
                        "id": str(id_),
                        "label": str(df["label"][id_]),
                        "sentence1": str(df["sentence1"][id_]),
                        "sentence2": self.DEFAULT_CONFIG_NAME
                        }





"""
ssh://wlw@49.7.213.26:22/home/wlw/anaconda3/envs/py37t181/bin/python -u /data/.pycharm_helpers/pydev/pydevd.py --multiproc --qt-support=auto --client 0.0.0.0 --port 37031 --file /data/wlw/emo-2301/MT-DNN-0321-new/tweeteval-main/0622-stats-tweeteval.py
Connected to pydev debugger (build 213.6777.50)
/data/wlw/emo-2301/MT-DNN-0321-new/data/tweeteval_sentiment/
Describe()
         Unnamed: 0            id  sentence2
count  59899.000000  59899.000000        0.0
mean   18661.121070  18661.121070        NaN
std    13794.460196  13794.460196        NaN
min        0.000000      0.000000        NaN
25%     6487.000000   6487.000000        NaN
50%    15665.000000  15665.000000        NaN
75%    30639.500000  30639.500000        NaN
max    45614.000000  45614.000000        NaN
Columns Index(['Unnamed: 0', 'id', 'sentence1', 'sentence2', 'label'], dtype='object')
         Unnamed: 0            id  sentence2           len
count  59899.000000  59899.000000        0.0  59899.000000
mean   18661.121070  18661.121070        NaN    103.757091
std    13794.460196  13794.460196        NaN     27.779167
min        0.000000      0.000000        NaN      6.000000
25%     6487.000000   6487.000000        NaN     85.000000
50%    15665.000000  15665.000000        NaN    110.000000
75%    30639.500000  30639.500000        NaN    125.000000
max    45614.000000  45614.000000        NaN    200.000000
{'neutral': 27479, 'positive': 21043, 'negative': 11377}
{'neutral': 0.4587555718793302, 'positive': 0.35130803519257414, 'negative': 0.18993639292809564}

Process finished with exit code 0

"""