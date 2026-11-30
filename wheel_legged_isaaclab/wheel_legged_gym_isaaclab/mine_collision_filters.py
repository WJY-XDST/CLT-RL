"""Keep CAD stop filtering outside the subtree replicated by PhysX."""


def disable_limit_block_collisions(stage, robot_path):
    from pxr import UsdPhysics

    group_prim = stage.GetPrimAtPath(robot_path + "/collision_filters/stops")
    if not group_prim or not group_prim.IsA(UsdPhysics.CollisionGroup):
        raise ValueError(f"Limit-block collision group is absent under {robot_path}")
    group = UsdPhysics.CollisionGroup(group_prim)
    paths = [str(path) for path in group.GetCollidersCollectionAPI().GetIncludesRel().GetTargets()]
    if len(paths) != 2 or any(not path.startswith(robot_path + "/") for path in paths):
        raise ValueError(f"Expected two limit-block colliders under {robot_path}, got {paths}")
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"Limit-block collider is absent at {path}")
        if not UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False):
            raise RuntimeError(f"Cannot disable collision on {path}")
    return [path.removeprefix(robot_path) for path in paths]


def relocate_collision_groups(stage, env_paths):
    from pxr import Sdf, UsdPhysics

    source_robot = env_paths[0] + '/Robot'
    source_path = source_robot + '/collision_filters'
    source = stage.GetPrimAtPath(source_path)
    if not source or not source.IsActive():
        return
    destination = '/World/mine_collision_filters'
    groups = [p for p in source.GetChildren() if p.IsA(UsdPhysics.CollisionGroup)]
    if not groups:
        return
    # CollisionGroup objects cannot be replicated by the PhysX cloner. Put
    # three shared groups on the scene and explicitly include every clone's
    # shapes; ground stays outside them, preserving ground contacts.
    for prim in groups:
        group = UsdPhysics.CollisionGroup.Define(stage, destination + '/' + prim.GetName())
        original = UsdPhysics.CollisionGroup(prim)
        for attribute in prim.GetAttributes():
            if attribute.HasAuthoredValueOpinion():
                group.GetPrim().CreateAttribute(attribute.GetName(), attribute.GetTypeName(),
                                               custom=attribute.IsCustom()).Set(attribute.Get())
        filtered = original.GetFilteredGroupsRel().GetTargets()
        group.CreateFilteredGroupsRel().SetTargets([
            Sdf.Path(destination + '/' + path.name) for path in filtered
        ])
        includes = original.GetCollidersCollectionAPI().GetIncludesRel().GetTargets()
        suffixes = []
        for path in includes:
            if not str(path).startswith(source_robot + '/'):
                raise ValueError('Stop collision group includes a shape outside the source robot')
            suffixes.append(str(path)[len(source_robot):])
        group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets([
            Sdf.Path(env_path + '/Robot' + suffix)
            for env_path in env_paths for suffix in suffixes
        ])
    source.SetActive(False)
