from copy import deepcopy

from scripts.inkling_official_cutoff import owned_gpu


def fixture():
    manifest = dict(image_sha256='sha256:pinned', selectors=[dict(key='owner', value='our-experiment')])
    container = dict(Image='sha256:pinned', Config=dict(Labels={'owner': 'our-experiment'}),
                     HostConfig=dict(DeviceRequests=[dict(Capabilities=[['gpu']])]))
    return manifest, container


def test_only_exact_owned_gpu_launch_is_selected():
    manifest, container = fixture()
    assert owned_gpu(container, manifest)
    unrelated = deepcopy(container)
    unrelated['Config']['Labels']['owner'] = 'unrelated-service'
    assert not owned_gpu(unrelated, manifest)
    container['Image'] = 'sha256:other'
    assert not owned_gpu(container, manifest)


def test_cpu_scorers_and_unlabelled_containers_are_preserved():
    manifest, container = fixture()
    container['HostConfig']['DeviceRequests'] = None
    assert not owned_gpu(container, manifest)
    container['HostConfig']['DeviceRequests'] = [dict(Capabilities=[['gpu']])]
    container['Config']['Labels'] = None
    assert not owned_gpu(container, manifest)
