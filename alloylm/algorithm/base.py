import os
import uuid
from functools import partial

import numpy as np
from openai import AsyncClient
from pydantic import BaseModel


class InferArgs(BaseModel):
    model_url: str = "http://127.0.0.1:8000/v1"
    model_name: str = "ALLOYLM"
    api_key: str = os.environ.get("OPENAI_API_KEY", "EMPTY")
    interactive_mode: bool = False

    sample_args: dict = {
        "temperature": 1.0,
        "max_tokens": 2048,
        "top_p": 1.0,
        "extra_body": {
            # "top_k": 1, # an example
        },
    }
    others: dict = {
        # llm judger
        # "llm_judger_infer_args": InferArgs= None
    }

    def model_dump(self, *args, **kwargs):
        if "exclude" not in kwargs:
            kwargs["exclude"] = {"api_key"}
        else:
            kwargs["exclude"] = list(kwargs["exclude"]) + ["api_key"]
        return super().model_dump(*args, **kwargs)

    def get_client(self, client_type=AsyncClient):
        client = client_type(
            base_url=self.model_url,
            api_key=self.api_key,
            max_retries=0,  # it's important to avoid client re-sent request cause session management issues
        )
        sample_args = {**self.sample_args}
        if self.interactive_mode:
            sample_args["extra_body"] = {**sample_args.get("extra_body", {}), "session_id": uuid.uuid4().int}
        client.chat.completions.create = partial(client.chat.completions.create, model=self.model_name, **sample_args)
        if self.interactive_mode:
            original_close = client.close

            async def close_with_session_id():
                try:
                    await client.chat.completions.create(messages=[], model="")  # end session
                finally:
                    await original_close()

            client.close = close_with_session_id

        return client


class DatasetSummary(BaseModel):
    dataset_name: str
    task_data: list["TaskData"]
    metric: float = -1.0

    num_overlong: int = -1
    mean_input_tokens: int = -1
    mean_output_tokens: int = -1
    mean_num_turns: int = -1

    origin_num: int = 0
    result_num: int = 0

    # others
    others: dict = {}

    def model_post_init(self, context):
        self.metric = np.mean([d.metric for d in self.task_data])
        if len(self.task_data) > 0:
            self.mean_input_tokens = int(sum([d.input_tokens for d in self.task_data]) / len(self.task_data))
            self.mean_output_tokens = int(sum([d.output_tokens for d in self.task_data]) / len(self.task_data))
            self.mean_num_turns = int(sum([len(d.messages) for d in self.task_data]) / len(self.task_data))
        self.num_overlong = len([d for d in self.task_data if d.finish_reason != "stop"])

        self.result_num = len(self.task_data)


# Task


class Task:
    @classmethod
    async def infer(cls, task_data: "TaskData") -> "TaskData":
        raise NotImplementedError()

    @classmethod
    async def eval(cls, TaskData: "TaskData") -> "TaskData":
        raise NotImplementedError()

    @classmethod
    async def run_and_eval(cls, task_data: "TaskData") -> "TaskData":
        task_data = await cls.infer(task_data)
        task_data = await cls.eval(task_data)
        return task_data


class TaskData(BaseModel):
    id: str
    infer_args: InferArgs = InferArgs()

    # message
    messages: list[dict]
    tools: list[dict] | None = None
    finish_reason: str = ""

    # tokens
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    # for eval
    metric: float = -1.0

    # others: original data, extract answer
    others: dict = {}


class TaskItem(BaseModel):
    task_data: TaskData
    task_cls: type[Task]


# Dataset


class Dataset:
    def __init__(self, config: "DatasetConfig"):
        self.config = config

    def __getitem__(self, index) -> TaskItem:
        raise NotImplementedError()

    def summary(self, data: list[TaskData]) -> DatasetSummary:
        return DatasetSummary(
            dataset_name=self.config.name,
            task_data=data,
            origin_num=len(self),
            result_num=len(data),
        )

    async def lazy_init(self):
        pass  # do nothing by default


class DatasetConfig(BaseModel):
    name: str
    num_samples: int = -1  # use all items

    task_cls: object
    dataset_cls: object

    infer_args: InferArgs = InferArgs()

    async def build(self) -> "Dataset":
        dataset = self.dataset_cls(self)
        await dataset.lazy_init()
        return dataset


# Runner


class Runner:
    def __init__(self, dataset_configs: list[DatasetConfig]):
        self.datasets = {config.name: config.build() for config in dataset_configs}

    async def run(self) -> list[DatasetSummary]:
        pass
