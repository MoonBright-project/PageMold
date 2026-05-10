#pragma once

#define NV_PLATFORM_MAX_IOCTL_SIZE 16384
#include "uvm_linux_ioctl.h"

#include "nv.h"
#include "nvos.h"
#include "nv_escape.h"
#include "nv-unix-nvos-params-wrappers.h"

#include <class/cl0080.h>  // NV01_DEVICE_0
#include <class/cl2080.h>  // NV20_SUBDEVICE_0
#include <class/clc461.h>  // TURING_USERMODE_A
#include <class/cl90f1.h>  // FERMI_VASPACE_A
#include <class/cla06c.h>  // KEPLER_CHANNEL_GROUP_A
#include <class/cl9067.h>  // FERMI_CONTEXT_SHARE_A
#include <class/clc56f.h>  // AMPERE_CHANNEL_GPFIFO_A
#include <class/clc7c0.h>  // AMPERE_COMPUTE_B

#include <ctrl/ctrl0000/ctrl0000gpu.h>
#include <ctrl/ctrla06c.h>  // KEPLER_CHANNEL_GROUP_A
#include <ctrl/ctrlc36f.h>  // VOLTA_CHANNELChannelGPFifoA