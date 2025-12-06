
from inference_agent_E import run_single_task, run_single_task_with_dag
from inference_agent_E import Perceptor, DEFAULT_PERCEPTION_ARGS, ADB_PATH, INIT_TIPS, INIT_SHORTCUTS, REASONING_MODEL
import torch
import os
import json
import shutil
from MobileAgentE.DFC_module import MultiAppIntentManager
import time
import glob


def initialize_dag_manager(json_base_path="jsons"):
    """
    初始化多应用DAG管理器，从指定目录结构加载所有应用的intents

    Args:
        json_base_path: 包含应用JSON文件的根目录

    Returns:
        MultiAppIntentManager: 初始化的DAG管理器
    """
    multi_app_manager = MultiAppIntentManager()

    # 遍历基础目录下的所有子目录
    app_dirs = [d for d in os.listdir(json_base_path)
                if os.path.isdir(os.path.join(json_base_path, d))]

    loaded_apps = []

    for app_dir in app_dirs:
        app_path = os.path.join(json_base_path, app_dir)
        intent_files = glob.glob(os.path.join(app_path, "intent.json"))

        for intent_file in intent_files:
            try:
                with open(intent_file, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                    multi_app_manager.load_app_from_json(json_data)
                    loaded_apps.append(json_data['package_name'])
                    print(f"Loaded app: {json_data['package_name']} from {intent_file}")
            except Exception as e:
                print(f"Error loading {intent_file}: {e}")

    print(f"Successfully loaded {len(loaded_apps)} apps: {loaded_apps}")
    return multi_app_manager

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log_root", type=str, default=None)
    parser.add_argument("--run_name", type=str, default="test")
    parser.add_argument("--instruction", type=str, default="I want to create a note titled 'Shopping List' with content 'Milk, Bread, Eggs, and Apples'.")
    parser.add_argument("--tasks_json", type=str, default=None)
    parser.add_argument("--specified_tips_path", type=str, default=None)
    parser.add_argument("--specified_shortcuts_path", type=str, default=None)
    parser.add_argument("--setting", type=str, default="individual", choices=["individual", "evolution"])
    parser.add_argument("--max_itr", type=int, default=40)
    parser.add_argument("--max_consecutive_failures", type=int, default=5)
    parser.add_argument("--max_repetitive_actions", type=int, default=5)
    parser.add_argument("--overwrite_task_log_dir", action="store_true", default=False)
    parser.add_argument("--enable_experience_retriever", action="store_true", default=False)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--screenrecord", action="store_true", default=False)

    args = parser.parse_args()
    torch.manual_seed(args.seed)

    if args.log_root is None:
        args.log_root = f"logs/{REASONING_MODEL}/mobile_agent_E"

    if args.instruction is None and args.tasks_json is None:
        raise ValueError("You must provide either instruction or tasks_json.")
    if args.instruction is not None and args.tasks_json is not None:
        raise ValueError("You cannot provide both instruction and tasks_json.")
    
    default_perceptor_args = DEFAULT_PERCEPTION_ARGS

    print("Initializing DAG manager from jsons directory...")
    multi_app_manager = initialize_dag_manager("jsons")
    multi_app_manager.list_apps()
    # run inference
    if args.instruction is not None:
        # single task inference
        try:
            run_single_task_with_dag(
                args.instruction,
                run_name=args.run_name,
                log_root=args.log_root,
                tips_path=args.specified_tips_path,
                shortcuts_path=args.specified_shortcuts_path,
                persistent_tips_path=None,
                persistent_shortcuts_path=None,
                dag_manager=multi_app_manager,
                target_package="com.example.notes",
                max_itr=args.max_itr,
                max_consecutive_failures=args.max_consecutive_failures,
                max_repetitive_actions=args.max_repetitive_actions,
                overwrite_log_dir=args.overwrite_task_log_dir,
                enable_experience_retriever=args.enable_experience_retriever,
                temperature=args.temperature,
                screenrecord=args.screenrecord
            )
        except Exception as e:
            print(f"Failed when doing task: {args.instruction}")
            print("ERROR:", e)
    else:
        # multi task inference
        task_json = json.load(open(args.tasks_json, "r"))
        if "tasks" in task_json:
            tasks = task_json["tasks"]
        else:
            tasks = task_json

        perceptor = Perceptor(ADB_PATH, perception_args=default_perceptor_args)
        
        run_log_dir = f"{args.log_root}/{args.run_name}"
        os.makedirs(run_log_dir, exist_ok=True)
        
        if args.setting == "individual":
            ## invidual setting ##
            persistent_tips_path = None
            persistent_shortcuts_path = None

        elif args.setting == "evolution":
            ## evolution setting: tasks share a persistent long-term memory with continue updating tips and shortcuts ##
            persistent_tips_path = os.path.join(run_log_dir, "persistent_tips.txt")
            persistent_shortcuts_path = os.path.join(run_log_dir, "persistent_shortcuts.json")

            if args.specified_tips_path is not None:
                shutil.copy(args.specified_tips_path, persistent_tips_path)
            elif os.path.exists(persistent_tips_path):
                pass
            else:
                with open(persistent_tips_path, "w") as f:
                    init_knowledge = INIT_TIPS
                    f.write(init_knowledge)
            
            if args.specified_shortcuts_path is not None:
                shutil.copy(args.specified_shortcuts_path, persistent_shortcuts_path)
            elif os.path.exists(persistent_shortcuts_path):
                pass
            else:
                with open(persistent_shortcuts_path, "w") as f:
                    json.dump(INIT_SHORTCUTS, f, indent=4)
        else:
            raise ValueError("Invalid setting:", args.setting)
        
        error_tasks = []
        print(f"INFO: Running tasks from {args.tasks_json} using {args.setting} setting ...")
        for i, task in enumerate(tasks):
            ## if future tasks are visible, specify them in the args ##
            future_tasks = [t['instruction'] for t in tasks[i+1:]]

            print("\n\n### Running on task:", task["instruction"])
            print("\n\n")
            instruction = task["instruction"]
            if "task_id" in task:
                task_id = task["task_id"]
            else:
                task_id = args.tasks_json.split("/")[-1].split(".")[0] + f"_{args.setting}" + f"_{i}"
            try:
                run_single_task(
                    instruction,
                    future_tasks=future_tasks,
                    log_root=args.log_root,
                    run_name=args.run_name,
                    task_id=task_id,
                    tips_path=args.specified_tips_path,
                    shortcuts_path=args.specified_shortcuts_path,
                    persistent_tips_path=persistent_tips_path,
                    persistent_shortcuts_path=persistent_shortcuts_path,
                    perceptor=perceptor,
                    perception_args=default_perceptor_args,
                    max_itr=args.max_itr,
                    max_consecutive_failures=args.max_consecutive_failures,
                    max_repetitive_actions=args.max_repetitive_actions,
                    overwrite_log_dir=args.overwrite_task_log_dir,
                    enable_experience_retriever=args.enable_experience_retriever,
                    temperature=args.temperature,
                    screenrecord=args.screenrecord
                )
                print("\n\nDONE:", task["instruction"])
                print("IMPORTANT: Please reset the device as needed before running the next task!")
                input("Press Enter to continue to next task ...")
            except Exception as e:
                print(f"Failed when doing task: {instruction}")
                print("ERROR:", e)
                error_tasks.append(task_id)
        
        error_task_output_path = f"{run_log_dir}/error_tasks.json"
        with open(error_task_output_path, "w") as f:
            json.dump(error_tasks, f, indent=4)

if __name__ == "__main__":
    main()

