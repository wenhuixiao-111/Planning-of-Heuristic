# The code is modified based on Automatic Prompt Optimization with "Gradient Descent" and Beam Search
# https://arxiv.org/abs/2305.03495

from .prompts.log_prompt_templates import *
from .prompts.gradient_descent_prompts import example_template, optimize_prompt_tempelate_single, \
    optimize_prompt_tempelate, gradient_prompt_tempelate,\
    ascend_gradient_prompt_tempelate, ascend_optimize_prompt_tempelate, ascend_optimize_prompt_tempelate_single
from ..utils import *
import re
import numpy as np
import ast
class GradientDescent():
    def __init__(self, 
                 task, 
                 base_model, 
                 optim_model,
                 print_log = True,
                 logger = None,
                 num_new_prompts = 1,prompt_length_limit=8):

        self.task = task
        self.base_model = base_model
        self.optim_model = optim_model
        self.logger = logger
        self.print_log = print_log if logger is not None else False
        self.num_new_prompts = num_new_prompts
        self.use_correct_examples = False
        self.prompt=f"""
            You are an expert in the domain of optimization heuristics . Your task is to design heuristics that can effectively solve optimization problems.
Firstly,describe your new heuristic in one
sentence. The description must start with ‘<start>’ and end with ‘<end>’. 
Next, implement it in Python as a function named ’heuristics’.The `heuristics` function takes as input a distance matrix, and returns prior indicators of how bad it is to include each edge in a solution. The return is of the same shape as the input.
All inputs and outputs are Numpy arrays.
Do not give additional explanations.
            """
        self.prompts = f"""You are an expert in the domain of optimization heuristics. Your task is to design heuristics that help designing a novel score function that scoring a set of bins to assign an item. \
In each step, the item will be assigned to the bin with the maximum score. If the rest capacity of a bin equals the maximum capacity, it will not be used. The final goal is to minimize the number of used bins.\
Firstly,describe your new heuristic in one
sentence. The description must start with ‘<start>’ and end with ‘<end>’. 
Next, implement it in Python as a function named ’score’.The `score` function takes two inputs: ’item’ and ’bins’. The function
should return one output: ’scores’.'item' and 'bins' are the size of current item and the rest capacities of feasible bins, which are larger than the item size. \
The output named 'scores' is the scores for the bins for assignment. Note that 'item' is of type int, while 'bins' and 'scores' are both Numpy arrays. The novel function should be sufficiently complex in order to achieve better performance. It is important to ensure self-consistency.Do
not give additional explanations."""
        self.optimize_prompt_tempelate = optimize_prompt_tempelate_single \
            if num_new_prompts == 1 else optimize_prompt_tempelate
        self.ascend_optimize_prompt_tempelate = ascend_optimize_prompt_tempelate_single \
            if num_new_prompts == 1 else ascend_optimize_prompt_tempelate
        self.gradient_prompt_tempelate = gradient_prompt_tempelate
        self.ascend_gradient_prompt_template = ascend_gradient_prompt_tempelate
        self.example_template = example_template
        self._batch_forward_func = self.base_model.batch_forward_func

    def forward(self, batch, cur_algorithm):
        batch_size = len(batch['question'])
        batch_algorithm = cur_algorithm
        preds, algorithm = self.task.batch_clean_response(batch_algorithm)
        correct = self.task.cal_correct(preds)
        metrics = self.task.cal_metric(preds)
        rewards = self.task.cal_reward(preds)
        batch_logs = []
        for i in range(batch_size):
            batch_logs.append({
                'cur_prompt': cur_algorithm,
                'algorithm': algorithm[i],
                'pred':preds[i],
                'reward':preds[i],
                })
        
        forward_output = {
            'cur_algorithm': cur_algorithm,
            'correct':correct,
            'examples':batch_logs,
            'reward':np.mean(rewards),
            'acc':np.mean(correct),
            }
        
        if self.print_log:
            log_str = forward_log_tempelate.format(
                cur_prompt=cur_algorithm,
                batch_prompts=batch_algorithm,
                preds=preds,
                correct=forward_output['correct'],
                acc=forward_output['acc'],
                reward=forward_output['reward'])
            self.logger.info(log_str)
        return forward_output
    
    
    def _clean_self_eval_score(self, response):
        return re.findall(r'\d+', response)[-1]
    
    
    def _split_error_and_correct_examples(self, forward_output): 
        error_examples = []
        correct_examples = []
        count = 0
        for i, example in enumerate(forward_output['examples']):
            if forward_output['correct'][i]==0:
                count += 1
                error_examples.append(self.example_template.format(
                    index=count,
                    prediction=example['pred'],
                    reward=example['reward'],
                    algorithm=example['algorithm']
                    ))
            elif forward_output['correct'][i]==1:
                count += 1
                correct_examples.append(self.example_template.format(
                    index=count,
                    prediction=example['pred'],
                    reward=example['reward'],
                    algorithm=example['algorithm']))
            else:
                raise ValueError(f'_get_error_examples: invalid correct number {i} {forward_output}.')
        error_string = ''.join(error_examples)
        correct_string = ''.join(correct_examples)
        return error_string, correct_string

    def _build_prompt_trajectory_str(self, prompts):
        prompt_path_str = ""
        prompt_path_str_tempelate = "({index}) {prompt}\n"
        for i, prompt in enumerate(prompts):
            prompt_path_str += prompt_path_str_tempelate.format(index=i,prompt=prompt)
        return prompt_path_str
        
    def cal_gradient(self, cur_algorithm, example_string, gradient_prompt_tempelate):
        gradient_prompt = gradient_prompt_tempelate.format(cur_algorithm=cur_algorithm,
                                                                example_string=example_string)
        gradient = self.optim_model.generate(gradient_prompt)

        if self.print_log:
            log_str = gradient_log_tempelate.format(gradient_prompt=gradient_prompt,
                                                    gradient=gradient)

            self.logger.info(log_str)

        return gradient

    def _clean_optim_response(self, optim_response):
        matches=[]
        matches.append(optim_response)
        return matches

    def optimize(self, cur_prompt, example_string, gradient, trajectory_prompts, 
                 steps_per_gradient, optimize_prompt_tempelate,cur_algorithm):
        optimize_prompt = optimize_prompt_tempelate.format(
            cur_prompt=cur_prompt,
            cur_algorithm=cur_algorithm,
            example_string=example_string, 
            gradient=gradient, 
            trajectory_prompts=trajectory_prompts,
            steps_per_gradient=steps_per_gradient)
        response = self.optim_model.generate(optimize_prompt)
        optimized_algorithm = self._clean_optim_response(response)
        if self.print_log:
            log_str = optimize_log_tempelate.format(optimize_prompt=optimize_prompt,
                                                    response=response,
                                                    optimized_prompt=optimized_algorithm)
            self.logger.info(log_str)

        return optimized_algorithm
    
    def _all_correct_exception(self, cur_prompt, forward_output, correct_string, helper_data,cur_algorithm):
        
        gradient = self.cal_gradient(
            cur_algorithm=cur_algorithm,
            example_string=correct_string,
            gradient_prompt_tempelate=self.ascend_gradient_prompt_template)
        
        trajectory_prompts = helper_data['trajectory_algorithm']
        gradient_descent_output = forward_output
        optimized_prompts = self.optimize(
            cur_prompt=cur_prompt, 
            example_string=correct_string, 
            gradient=gradient, 
            trajectory_prompts=trajectory_prompts,
            steps_per_gradient=self.num_new_prompts,
            optimize_prompt_tempelate=self.ascend_optimize_prompt_tempelate,
            cur_algorithm=cur_algorithm,
            )
        gradient_descent_output['example_string'] = correct_string
        gradient_descent_output['gradient'] = gradient
        gradient_descent_output['optimized_prompts'] = optimized_prompts
        return gradient_descent_output
    
    def gradient_descent_step(self, batch, helper_data,cur_algorithm):
        self.logger.info(f'cur_prompt: {cur_algorithm}')
        cur_prompt =self.prompt
        alg=[]
        alg.append(cur_algorithm)
        forward_output = self.forward(batch=batch, cur_algorithm=alg)
        error_string, correct_string = self._split_error_and_correct_examples(forward_output=forward_output)
        if forward_output['acc']==1:
            gradient_descent_output = self._all_correct_exception(
                cur_algorithm=cur_algorithm,
                cur_prompt=cur_prompt, 
                forward_output=forward_output,
                correct_string=correct_string,
                helper_data=helper_data)
            return gradient_descent_output

        gradient = self.cal_gradient(
            cur_algorithm=cur_algorithm,
            example_string=error_string,
            gradient_prompt_tempelate=self.gradient_prompt_tempelate)
        
        trajectory_prompts = helper_data['trajectory_algorithm']
        trajectory_prompts = self._build_prompt_trajectory_str(trajectory_prompts)
        
        optimized_prompts = self.optimize(
            cur_prompt=cur_prompt, 
            example_string=error_string, 
            gradient=gradient, 
            trajectory_prompts=trajectory_prompts,
            steps_per_gradient=self.num_new_prompts,
            optimize_prompt_tempelate=self.optimize_prompt_tempelate,cur_algorithm=cur_algorithm)
        
        gradient_descent_output = forward_output
        gradient_descent_output['example_string'] = error_string
        gradient_descent_output['gradient'] = gradient
        gradient_descent_output['optimized_prompts'] = optimized_prompts
        return gradient_descent_output
    
    def __call__(self, batch, cur_algorithm,helper_data=None):
        gradient_descent_output = self.gradient_descent_step(batch=batch, helper_data=helper_data,cur_algorithm=cur_algorithm)
        return gradient_descent_output