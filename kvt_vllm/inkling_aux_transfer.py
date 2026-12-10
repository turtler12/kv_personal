"""Selector-free service composing exact native auxiliary and single-pass Mini."""

from pathlib import Path

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_singlepass_transfer as single
from kvt_vllm.inkling_aux_device import NativeAuxDeviceMixin, NativeAuxDeviceServiceMixin
from kvt_vllm.inkling_transfer import digest, file_digest

SCOPE = 'native-auxiliary-singlepass-mini-cuda-ipc-v1'


class AuxiliaryWorker(NativeAuxDeviceMixin, single.SinglePassWorker):
    pass


class Service(NativeAuxDeviceServiceMixin, single.Service):
    scope = SCOPE

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        settings['worker_extension_cls'] = 'kvt_vllm.inkling_aux_transfer.AuxiliaryWorker'

    def implementation_digest(self):
        return implementation_digest()


def implementation_digest():
    return digest([single.implementation_digest(), *[file_digest(Path(__file__).with_name(name)) for name in
                   ('inkling_aux_transfer.py', 'inkling_aux_device.py', 'inkling_official_auxiliary.py')]])


if __name__ == '__main__':
    # The auxiliary-specific client owns its extra arena and composite recipe.
    def unsupported_measurement(args):
        raise ValueError('use kvt_vllm.inkling_aux_timing for composite measurements')

    fast.main(service=Service, measurement=unsupported_measurement)
