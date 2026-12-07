using UnityEngine;

/// <summary>
/// What a street prop tells <see cref="CityDressing"/> about itself, on the prop prefab's root. Without it the dressing
/// measures everything from the mesh, as it does for the Modular City Pack's props: which way an arm reaches, which side
/// of a bench has the backrest, which side of a shelter is open. Those measurements are guesses fitted to that pack's
/// models. A prop that carries this component states the answer instead.
///
/// <para>The street kit's prefabs (<c>Assets/StreetKit/Prefabs</c>) carry it; <c>StreetKitBuilder</c> fills it from
/// <c>Models/props.json</c>, which the kit's generator writes.</para>
/// </summary>
[DisallowMultipleComponent]
public class CityPropHints : MonoBehaviour
{
    [Tooltip("Whether 'front' below is used. Off: the dressing measures the front from the mesh.")]
    public bool hasFront;
    [Tooltip("The side turned towards the road, as (x, z) in the prefab's own frame: a light's arm, the way a bench " +
             "faces, a shelter's open side. Used where the dressing turns a prop to the road (not for props laid along " +
             "or across a street, which go by their longer side).")]
    public Vector2 front = Vector2.up;
    [Tooltip("A bus shelter that stands at the kerb, not in the middle of the footpath: it then leaves the lane along " +
             "the facades free.")]
    public bool atKerb;
}
