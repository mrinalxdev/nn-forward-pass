import pyopencl as cl
import pyopencl.array as cl_array
import numpy as np
import gzip
import struct
import time


class NeuralNetwork :
    def __init__(self, platform_id=0, device_id=0):
        self.platform = cl.get_platforms()[platform_id]
        self.device = self.platform.get_devices()[device_id]
        self.context = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.context)
        
        
        self._build_programs()
        self.layer_sizes = [784, 512, 256, 10]
        self.weights = []
        self.biases = []
        
        self._initialize_parameters()
    
    def _build_programs(self):
        with open('kernels.c', 'r') as f:
            kernel_code = f.read()
            
        self.program = cl.Program(self.context, kernel_code).build()
        
    
    def _initialize_parameters(self):
        for i in range(len(self.layer_sizes) - 1):
            
        