using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class ScreenSpawn : MonoBehaviour
{
    // Values are assigned explicitly. Unity serialises enum fields by integer, so the numbering
    // is part of every scene and prefab that stores a style — see the note on FORMATION_WALL
    // below, and the gap left at 5.
    public enum ScreenStyle
    {
        OFF = 0,
        OUTER_CIRCLE = 1,
        INNER_CIRCLE = 2,
        BOTTOM_CIRCLE = 3,
        ROTATING_CIRCLE = 4,

        // 5 was REAL_DRONE, and it is gone rather than deprecated: it placed a screen on a circle
        // at its drone's yaw, which is OUTER_CIRCLE with a zero offset/lookAtOffset (exactly the
        // outerCircle* defaults) and no boundary gate — and the gate is inactive anyway in a scene
        // with no SwarmManager, which is every real-drone scene. Every style now works off either
        // feed source (see DroneScreenBinding.feedIndex), so a real-drone-only style has nothing
        // left to express. The value itself is left unused so the two styles below keep the ids
        // already serialised in scenes and prefabs.

        // Curved video wall for SwarmPlaneController's vertical plane (the nadir configuration,
        // the other shared-heading one, has its own style below).
        // OUTER_CIRCLE places each screen at its own drone's yaw,
        // which collapses to a single stack of screens once every drone points the same way;
        // this style keeps the yaw (the wall as a whole sits in the direction the swarm is
        // looking) and resolves the collision from the drones' relative positions inside the
        // swarming plane. See UpdateFormationWallScreen.
        //
        // Appended rather than inserted next to OUTER_CIRCLE on purpose: Unity serialises
        // enum fields by integer value, so inserting a member would silently re-point every
        // scene and prefab that already stores a later style.
        //
        // Spelled out rather than left implicit, which is what the gap at 5 costs: dropping
        // REAL_DRONE without pinning this one closed the gap the comment above claims to
        // leave, moving FORMATION_WALL to 5 and FORMATION_MAP to 6 — and DJIScene, which
        // stores 6, silently became a nadir map layout.
        FORMATION_WALL = 6,

        // The nadir counterpart of FORMATION_WALL: a horizontal swarm with the gimbal pitched
        // straight down, stitched by PLANAR. Same grid machinery, but the frame it ranks in and
        // the frame it hangs in are both the pilot's own body heading rather than the swarming
        // plane, and each feed is rolled so the imagery is map-aligned. See
        // BuildFormationGridLayout / UpdateFormationMapScreen.
        //
        // The panel stands in front of the pilot exactly like the wall — the feeds are NOT laid
        // on the floor. A ground layout would be geometrically honest and useless: it puts the
        // whole display outside the comfortable gaze cone, and the pilot flies by looking down at
        // their feet instead of at the panorama. Tilting the map up onto a vertical panel keeps
        // the map reading (ahead is up, starboard is right) at the cost of a perspective that was
        // never real anyway.
        FORMATION_MAP = 7,

        // Not a layout: "pick whichever of the three configuration-driven layouts the swarm is
        // currently in" — OUTER_CIRCLE horizontal and looking out, FORMATION_MAP horizontal with
        // the gimbal down past FPVCameraScript.NadirPitch, FORMATION_WALL in the vertical plane.
        // The pairing is SwarmPlaneController's (StyleForConfiguration), which is also what
        // driveDisplayConfiguration pushes, so the automatic layout and the automatic stitcher
        // cannot end up describing different configurations.
        //
        // Resolved by InterfaceManager, which owns the style, and it pushes the CONCRETE result
        // down here: this value never reaches ScreenSpawn.screenStyle and no switch below has a
        // case for it. That is deliberate — a layout enum member with no layout would otherwise
        // have to be answered for in six places that only ever place screens.
        AUTO = 8
    }

    [Header("Display Settings")]
    [HideInInspector] public ScreenStyle screenStyle = ScreenStyle.OFF;

    [Header("VR Parameters")]
    [HideInInspector] public int width = 640;
    [HideInInspector] public int height = 360;

    [Header("Active Display Parameters")]
    [HideInInspector] public float radius = 2.0f;
    [HideInInspector] public float scale = 1.0f;
    [HideInInspector] public Vector3 offset = new Vector3(0.5f, -0.3f, 0.0f);
    [HideInInspector] public Vector3 lookAtOffset = new Vector3(0.0f, 0.0f, 0.0f);

    [Header("Special Settings")]
    [HideInInspector] public bool invertBottomScreen = false;
    [HideInInspector] public bool doubleView = false;
    [HideInInspector] public float rotatingCircleDistance = 2.0f;
    [HideInInspector] public int numScreens = 2;

    [Header("Formation Wall / Map Settings")]
    // Shared by FORMATION_WALL and FORMATION_MAP: the two styles differ in which frame they rank
    // and hang the grid in, not in how the grid itself is built, so a second copy of these four
    // would only ever be kept equal by hand.
    //
    // Clearance between neighbouring cells, as a multiple of the screen's own size. 1.0 makes
    // them touch exactly; anything above leaves a gap. Values below 1 are clamped away, since
    // the whole point of the style is that the screens do not overlap.
    [HideInInspector] public float formationWallPadding = 1.08f;
    // Columns in the grid. 0 = auto, which shapes the grid like the formation itself.
    [HideInInspector] public int formationWallColumns = 0;
    // Widest azimuth the wall may span, in degrees. Extra feeds go into extra rows rather than
    // wrapping around the pilot. 0 = unbounded.
    [HideInInspector] public float formationWallMaxSpanDeg = 120.0f;
    // Time constant (s) of the low-pass on the wall's azimuth and on each screen's glide
    // between cells. 0 = snap.
    [HideInInspector] public float formationWallSmoothTime = 0.15f;
    // Time constant (s) of the low-pass on each screen's display heading, for the styles that place
    // a screen at its own drone's yaw. Pushed from InterfaceManager. 0 = no filter.
    [HideInInspector] public float displayYawSmoothTime = 0.1f;

    // FORMATION_MAP only: roll each feed so its imagery is map-aligned (see the roll derivation
    // in BuildFormationGridLayout). Off leaves every screen upright, which is tidier but shows
    // the same ground rotated differently on adjacent feeds whenever the headings disagree.
    [HideInInspector] public bool formationMapRollScreens = true;

    [Header("Rendering")]
    [Tooltip("Layer the spawned feed screens are placed on, so the headset eye cameras " +
             "can be culled to render only these screens (and the panorama) rather than " +
             "the full world geometry. Must be an existing layer name (default 'UI').")]
    public string screenLayerName = "UI";

    [Tooltip("How often each visible feed screen re-renders its drone's FPV camera, in Hz. " +
             "This is the main frame-rate dial: the eye cameras are culled to the screens, so " +
             "every FPV render is a full pass over the world and they are the whole GPU cost. " +
             "The feeds are video, so 30 (matching PyUniSharingFast.sendInterval) reads as " +
             "normal footage while costing a third of what rendering them every headset frame " +
             "does. Cameras are staggered across frames, so the per-frame cost is flat rather " +
             "than N-at-once. 0 = render every frame (the pre-throttle behaviour).")]
    public float feedRenderHz = 30f;

    [Tooltip("Refresh rate, in Hz, for a feed screen the pilot is not looking at (outside " +
             "viewConeHalfAngleDeg of the head's forward). OUTER_CIRCLE puts screens all round " +
             "the pilot, and in recorded swarm flights 44% of the shown feeds were behind or " +
             "beside them at any moment -- each one a full-city render at feedRenderHz that " +
             "nobody could see. Off-view screens keep their stagger slot and render on one slot " +
             "in feedRenderHz/this, so one entering the view is refreshed at the full rate within " +
             "a slot. Only the feed screens are affected: the views being stitched into the " +
             "panorama are rendered by PyUniSharingFast's capture every sendInterval wherever the " +
             "pilot looks. Set equal to feedRenderHz to disable; 0 freezes off-view feeds.")]
    public float offViewFeedRenderHz = 5f;

    [Tooltip("Half-angle, in degrees, of the cone about the head's forward direction that counts " +
             "as in view, measured to the nearest edge of the screen. The Quest Pro's half-" +
             "diagonal field of view is ~60-65 deg, so the default leaves a margin a screen " +
             "cannot cross in less than a refresh slot even during a fast head turn.")]
    [Range(30f, 180f)] public float viewConeHalfAngleDeg = 80f;

    [Tooltip("Spread feed renders evenly over frames. The stitch capture renders its views all in " +
             "one frame (PyUniSharingFast, before this runs), and a feed render landing on top " +
             "makes that frame the one the headset misses. When this frame already has as many " +
             "FPV renders as the running average (rounded up), a due feed render waits one frame " +
             "(never more). Never delays a stitch capture.")]
    public bool levelFeedRenders = true;

    [Tooltip("Leave empty for the screens as they have always been: the Standard shader with the feed as emission " +
             "over a black base, which still reflects the scene's sky and sun as a faint veil over the picture. " +
             "With a material here (Swarm/Feed Screen, unlit) each screen shows its feed's own pixels and nothing " +
             "else, the same on every screen of the ring; the feed goes in its main texture. The scenic city sets it.")]
    public Material feedScreenMaterial;

    // GameObject references
    private OVRCameraRig cameraRig;
    private List<GameObject> swarm = new List<GameObject>();
    private List<GameObject> screens = new List<GameObject>();
    private GameObject arena;
    private GameObject screenParent;

    // Per-drone references resolved once at spawn so the per-frame update never
    // searches by name or calls GetComponent. Bound by spawn index (screen_i is
    // wired to swarm[i]'s FPV render texture at spawn), which stays valid even
    // though the shared swarm list itself may later be re-sorted in place
    // (AttitudeAlgorithm's LOCAL_CONVEXHULL sorts it every tick).
    private struct DroneScreenBinding
    {
        public GameObject drone;
        public GameObject screen;
        public Camera fpvCamera;
        // The gimbal driver on the same GameObject as fpvCamera. Owns the once-per-frame render
        // gate (EnsureRenderedThisFrame), which is how the feed refresh below and the stitch
        // capture in PyUniSharingFast share one render on a drone that is both shown and stitched.
        public FPVCameraScript fpvRenderer;
        public VelocityControl velocityControl;
        public AttitudeAlgorithm attitude;

        // Which feed source this binding reads. >= 0 indexes `realFeeds` (a real aircraft, whose
        // yaw and position arrive over shared memory and whose sim references above are all null);
        // -1 is a sim drone. Every layout reads its per-drone inputs through the accessors below
        // rather than off these fields directly, so a style works off either source.
        public int feedIndex;

        public bool IsRealFeed => feedIndex >= 0;
    }
    private readonly List<DroneScreenBinding> bindings = new List<DroneScreenBinding>();

    // --- Real-drone feed state, pushed in ------------------------------------
    // A real aircraft has no GameObject in the scene to read a Transform off — the DJI scene
    // contains no drones at all — so the four things the layouts need arrive here from
    // ImageSharing as it consumes DroneFeedSharedMemory. Kept in an array parallel to the
    // real-feed bindings, because ImageSharing only reads the mapping every `readInterval`
    // (0.05 s) and only for blocks carrying a new frame, while Update() places screens every
    // frame: the state has to persist between pushes.
    private struct RealFeedState
    {
        public bool hasFrame;
        public float yawDeg;          // display heading, headingOffsetDegrees already applied
        public Vector3 position;      // Unity-world left-handed, producer's latched origin
        public bool hasPose;          // the producer had a fix; false => no ranking key
        public float lastUpdateTime;  // Time.time of the last frame, for the freshness test
    }
    private RealFeedState[] realFeeds = new RealFeedState[0];

    // Frames older than this stop counting as live, so a drone that stops streaming drops out of
    // the layout instead of freezing in it. Pushed from ImageSharing.stitchFrameMaxAge so the
    // screens and the stitch selection agree on what "still flying" means.
    private float realFeedTimeout = 1.0f;

    // One warning per session for an unposed real feed, which cannot be ranked into a grid.
    private bool warnedUnposedFeed = false;

    /// <summary>
    /// Latest frame state for one real aircraft, called by ImageSharing as it consumes
    /// DroneFeedSharedMemory. <paramref name="index"/> is the zero-based drone id, which is also
    /// the screen index ("screen_i"). <paramref name="position"/> is only read when
    /// <paramref name="hasPose"/> is set, and both it and <paramref name="yawDeg"/> must be in the
    /// same yaw frame — see the headingOffsetDegrees note in ImageSharing.
    /// </summary>
    public void UpdateRealDroneFeed(int index, float yawDeg, Vector3 position, bool hasPose)
    {
        if (index < 0 || index >= realFeeds.Length)
        {
            return;
        }

        realFeeds[index].hasFrame = true;
        realFeeds[index].yawDeg = yawDeg;
        realFeeds[index].position = position;
        realFeeds[index].hasPose = hasPose;
        realFeeds[index].lastUpdateTime = Time.time;
    }

    /// <summary>How long a real feed's last frame stays live, in seconds.</summary>
    public void SetRealFeedTimeout(float seconds)
    {
        if (seconds > 0.0f)
        {
            realFeedTimeout = seconds;
        }
    }

    // Default parameters for each display mode
    // 1.3 rather than 1 (2026-11-05) so a walker 100-200 m out is big enough to stand out from
    // the facade behind it. 1.15 since 2026-11-27 (the user's test of the internal_4 screen-overlap
    // estimate: 54 deg wide at 2 m, overlap with the neighbour screen without much excess).
    // Every scene's InterfaceManager carries the same value; this default is what a style change
    // resets to, so the two must move together.
    private float outerCircleRadius = 2.0f;
    private float outerCircleScale = 1.15f;
    private Vector3 outerCircleOffset = new Vector3(0.0f, 0.0f, 0.0f);
    private Vector3 outerCircleLookAtOffset = new Vector3(0.0f, 0.0f, 0.0f);

    private float innerCircleRadius = 0.45f;
    private float innerCircleScale = 0.2f;
    private Vector3 innerCircleOffset = new Vector3(0.0f, -0.3f, 0.0f);
    private Vector3 innerCircleLookAtOffset = new Vector3(0.5f, -0.3f, 0.0f);

    private float bottomCircleRadius = 0.6f;
    private float bottomCircleScale = 0.25f;
    private Vector3 bottomCircleOffset = new Vector3(0.0f, -0.5f, 0.0f);
    private Vector3 bottomCircleLookAtOffset = new Vector3(0.0f, -0.5f, 0.0f);

    private float rotatingCircleRadius = 0.2f;
    private float rotatingCircleScale = 0.1f;
    private Vector3 rotatingCircleOffset = new Vector3(0.0f, -0.3f, 0.0f);
    private Vector3 rotatingCircleLookAtOffset = new Vector3(0.0f, 0.0f, 0.0f);

    // A grid needs both more standoff and smaller screens than the single ring of
    // OUTER_CIRCLE: at radius 3 / scale 0.55 a padded 16:9 screen subtends ~20 deg, so the
    // 120 deg span budget holds 6 columns and four rows stack ~1.8 m of height. Halving the
    // scale is what buys more columns, since the pitch is proportional to the screen width.
    private float formationWallRadius = 2.0f;
    private float formationWallScale = 0.55f;
    private Vector3 formationWallOffset = new Vector3(0.0f, 0.0f, 0.0f);
    private Vector3 formationWallLookAtOffset = new Vector3(0.0f, 0.0f, 0.0f);

    // Same grid, same standoff — but a rolled screen sweeps out its own diagonal, so the map's
    // cells are up to ~1.84x taller than the wall's for a 16:9 feed at 45 deg of roll. Starting
    // one notch smaller keeps a nadir formation inside the same span budget; the roll expansion
    // is computed exactly per frame (see BuildFormationGridLayout), this is only the default.
    private float formationMapRadius = 2.0f;
    private float formationMapScale = 0.45f;
    private Vector3 formationMapOffset = new Vector3(0.0f, 0.0f, 0.0f);
    private Vector3 formationMapLookAtOffset = new Vector3(0.0f, 0.0f, 0.0f);

    private SwarmManager swarmManager;
    private bool pointInwards = false;
    private ScreenStyle previousScreenStyle;
    private InterfaceManager interfaceManager;

    // Drones whose individual feeds are suppressed because they are currently
    // composited into the stitched panorama (driven by PyUniSharingFast). Matched
    // by GameObject reference. Pass null/empty to show all feeds again.
    private readonly HashSet<GameObject> stitchedDronesToHide = new HashSet<GameObject>();

    // The real-feed counterpart, keyed by feed index (= drone id) because a real aircraft has
    // no GameObject in the scene to match on. Pushed by ImageSharing.PublishStitchBlocks, which
    // is the component that chooses which feeds go into the panorama out there; it applies the
    // same gate PyUniSharingFast applies to the set above (PyUniSharingFast.HideStitchedFeeds).
    private readonly HashSet<int> stitchedFeedsToHide = new HashSet<int>();

    public bool IsSpawned => screens.Count > 0;

    /// <summary>
    /// The spawned feed screens in spawn-index order — <c>Screens[i]</c> is <c>"screen_i"</c>.
    ///
    /// Exposed so a consumer that drives the textures (ImageSharing, on the real-drone path) can
    /// take the screens from here rather than searching the scene for the "Screen" tag.
    /// <see cref="GameObject.FindGameObjectsWithTag"/> only returns ACTIVE objects, and the layouts
    /// legitimately deactivate a screen whose feed has not arrived — which, at spawn time, is every
    /// one of them.
    /// </summary>
    public IReadOnlyList<GameObject> Screens => screens;

    /// <summary>
    /// The feed screen bound to a sim drone (the swarm list's root GameObject), or null. By binding rather than by
    /// index, because the swarm list can be re-sorted in place while the bindings keep their spawn order.
    /// ExperimentRecorder reads it to log whether each drone's feed was on screen.
    /// </summary>
    public GameObject ScreenFor(GameObject drone)
    {
        foreach (DroneScreenBinding b in bindings)
        {
            if (b.drone == drone) return b.screen;
        }
        return null;
    }

    /// <summary>The sim drone whose feed a screen carries, or null (a real feed has no drone object).</summary>
    public GameObject DroneFor(GameObject screen)
    {
        foreach (DroneScreenBinding b in bindings)
        {
            if (b.screen == screen) return b.drone;
        }
        return null;
    }

    /// <summary>Whether a sim drone's feed is hidden because its view is in the panorama: not on a screen of its own, but
    /// still in front of the pilot. ExperimentRecorder reads it, with whether that panorama is still live.</summary>
    public bool IsHiddenInPanorama(GameObject drone) => stitchedDronesToHide.Contains(drone);

    // Set which drones' individual feeds to hide because they already appear in
    // the stitched panorama. Called by PyUniSharingFast; null/empty restores all.
    public void SetStitchedDronesHidden(IEnumerable<GameObject> drones)
    {
        stitchedDronesToHide.Clear();
        if (drones != null)
        {
            foreach (var d in drones)
            {
                if (d != null) stitchedDronesToHide.Add(d);
            }
        }
    }

    /// <summary>
    /// The real-feed form of <see cref="SetStitchedDronesHidden"/>: the feed indices (drone ids)
    /// currently composited into the panorama. Called by ImageSharing, which both selects them and
    /// applies the hide gate (<c>PyUniSharingFast.HideStitchedFeeds</c>) — so null/empty here means
    /// "show every feed", whether because the toggle is off, the panorama is down, or nothing is
    /// being published.
    /// </summary>
    public void SetStitchedRealFeedsHidden(IEnumerable<int> droneIds)
    {
        stitchedFeedsToHide.Clear();
        if (droneIds != null)
        {
            foreach (int id in droneIds)
            {
                stitchedFeedsToHide.Add(id);
            }
        }
    }

    // Function to spawn screens for the drones in the swarm
    public void SpawnScreens(List<GameObject> swarm = null)
    {
        // The per-drone feed resolution must match the block images PyUniSharingFast
        // captures for the stitcher. PyUniSharingFast is the single source of truth:
        // if its block resolution differs, adopt it here once, at spawn time (done
        // before the render textures / aspect ratios below are built from width/height).
        // With stitching off nothing reads these textures but the screens, so InterfaceManager's
        // size stands and the block envelope (1280x720) does not apply.
        PyUniSharingFast stitchSharing = FindObjectOfType<PyUniSharingFast>();
        if (stitchSharing != null && stitchSharing.StitchingEnabled &&
            (width != stitchSharing.BlockImageWidth || height != stitchSharing.BlockImageHeight))
        {
            Debug.Log($"[ScreenSpawn] Overriding feed resolution {width}x{height} with " +
                      $"PyUniSharingFast block resolution {stitchSharing.BlockImageWidth}x{stitchSharing.BlockImageHeight}.");
            width = stitchSharing.BlockImageWidth;
            height = stitchSharing.BlockImageHeight;
        }

        // Find the OVRCameraRig in the scene if not already assigned. Fall back to
        // FindObjectOfType so it resolves even if the rig isn't tagged 'Player'.
        if (cameraRig == null)
        {
            cameraRig = GameObject.FindGameObjectWithTag("Player")?.GetComponent<OVRCameraRig>();
            if (cameraRig == null)
            {
                cameraRig = FindObjectOfType<OVRCameraRig>();
            }
            if (cameraRig == null)
            {
                Debug.LogWarning("No OVRCameraRig found in the scene!");
            }
        }

        // Find the arena in the scene
        if (arena == null)
        {
            arena = GameObject.FindGameObjectWithTag("Arena");
            if (arena == null)
            {
                Debug.LogWarning("No GameObject with tag 'Arena' found in the scene!");
            }
        } 
    
        // Get the swarm manager instance and add the event listener
        if (swarm != null)
        {
            // Get the swarm manager instance
            swarmManager = SwarmManager.Instance;

            // Add the swarmParamsChanged event listener
            swarmManager.swarmParamsChanged += OnSwarmParamsChanged;
        }

        // Store the swarm list
        this.swarm = swarm;

        // Create an empty GameObject to serve as the parent for all screens
        screenParent = new GameObject("ScreenParent");

        // Resolve the layer the feed screens live on so the headset eye cameras
        // can be culled to render only these (and the panorama). Resolve once and
        // warn if the layer is missing, rather than silently leaving screens on
        // Default (where the eye-camera cull couldn't exclude the world geometry).
        int screenLayer = LayerMask.NameToLayer(screenLayerName);
        if (screenLayer < 0)
        {
            Debug.LogWarning($"[ScreenSpawn] Layer '{screenLayerName}' does not exist; " +
                             "feed screens will stay on the Default layer. Add the layer " +
                             "(Project Settings > Tags and Layers) or fix screenLayerName.");
        }

        // Determine how many screens to create. No swarm list means the real-drone path, where the
        // feeds arrive over shared memory (ImageSharing) rather than from FPV cameras in this scene
        // and `numScreens` is the fleet size the operator configured.
        bool realFeedSpawn = swarm == null;
        int count = realFeedSpawn ? numScreens : swarm.Count;

        for (int i = 0; i < count; i++)
        {
            int droneNumber = i;

            // Create a screen using a quad
            GameObject screen = GameObject.CreatePrimitive(PrimitiveType.Quad);

            // CreatePrimitive adds a MeshCollider, and the screens move every frame: a moving
            // static collider is re-inserted into the physics scene on each move, for a collider
            // nothing queries (PyUniSharingFast's scene-plane raycast skips "Screen" hits, and
            // ImageSharing takes its screens from Screens, not from physics). An emissive screen
            // also neither casts nor needs shadows, and a shadow-receiving object in view is what
            // pulls the eye cameras into the shadow pipeline in scenes whose sun casts shadows.
            Destroy(screen.GetComponent<Collider>());
            MeshRenderer screenRenderer = screen.GetComponent<MeshRenderer>();
            screenRenderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            screenRenderer.receiveShadows = false;

            // Name the screen
            screen.name = "screen_" + droneNumber;

            // Parent the screen under the screenParent GameObject
            screen.transform.parent = screenParent.transform;

            // Set the tag of the screen to 'Screen'
            screen.tag = "Screen";

            // Put the screen on the feed-screen layer so the headset eye cameras
            // can render only these. Quads have no children, so setting the layer
            // on the screen itself is enough.
            if (screenLayer >= 0)
            {
                screen.layer = screenLayer;
            }

            // Add the screen to the screens list
            screens.Add(screen);

            // Create a render texture
            RenderTexture rt = new RenderTexture(width, height, 24);
            // Mipmapped because the feed resolution is sized for the largest layout
            // (OUTER_CIRCLE, ~1:1 with a Quest Pro's ~22 px/deg at 1024 px) and the grid
            // layouts show the same texture on screens half that size: without mips that is
            // 1.7x minification, which shimmers as the drones move. The stitch capture reads
            // mip 0 (AsyncGPUReadback), so the stitcher's input is unchanged.
            rt.useMipMap = true;
            rt.autoGenerateMips = true;
            rt.filterMode = FilterMode.Trilinear;

            // CityLighting (the scenic city) rebuilds each pixel's world position from this depth buffer, out to
            // the far plane: a float depth keeps that exact where 24 bits are a metre apart. Other scenes keep
            // the default.
            if (CityLighting.Active != null) rt.depthStencilFormat = CityLighting.FeedDepthFormat;

            // Name the render texture 'rt_' followed by the drone number
            rt.name = "rt_" + droneNumber;

            // Create a new Material object
            Material screenMaterial;
            if (feedScreenMaterial != null)
            {
                // Unlit: the feed's pixels as they are. The texture is sharpened where a screen is seen at a slant,
                // which the screens beside the pilot on the ring are.
                screenMaterial = new Material(feedScreenMaterial);
                screenMaterial.mainTexture = rt;
                rt.anisoLevel = 4;
            }
            else
            {
            screenMaterial = new Material(Shader.Find("Standard"));

            // Black for a sim feed, where only the emission map carries the image; white on the
            // real-drone path, where ImageSharing assigns the frame to `mainTexture` (albedo) as
            // well and a black base would multiply it away.
            //
            // Keyed on which spawn path this is, not on the screen style: it used to test for
            // ScreenStyle.REAL_DRONE, which made the base colour depend on a layout choice that
            // has nothing to do with where the pixels come from — and now that a real-drone scene
            // runs FORMATION_WALL like any other, that test would never fire.
            screenMaterial.color = realFeedSpawn ? Color.white : Color.black;

            // Set the smoothness to 0
            screenMaterial.SetFloat("_Glossiness", 0f);

            // Name the material 'screenMaterial'
            screenMaterial.name = "screenMaterial" + droneNumber;

            // Set the emission map to the render texture
            screenMaterial.SetTexture("_EmissionMap", rt);

            // Set the emission color to white
            screenMaterial.SetColor("_EmissionColor", Color.white);

            // Set the emission global illumination to baked
            screenMaterial.globalIlluminationFlags = MaterialGlobalIlluminationFlags.BakedEmissive;

            // Turn on emission for the material
            screenMaterial.EnableKeyword("_EMISSION");
            }

            // Set the screens material to the screen material
            screen.GetComponent<Renderer>().material = screenMaterial;

            // The feed's aspect ratio at the layout's scale. Until 2026-11-26 this left out `scale`, which then
            // reached the quads only on an inspector edit or a style change: a fresh Play showed OUTER_CIRCLE at 1.0
            // while every field (and _session.json's screenScale) said 1.3. The recorder now logs the quad itself.
            screen.transform.localScale = new Vector3((float)width / height, 1f, 1f) * scale;

            if (swarm != null && i < swarm.Count)
            {
                // Find the camera object on the drone called 'FPV'
                GameObject drone = swarm[i];
                Transform camera = drone.transform.Find("FPV");

                // Get the camera and set the aspect ratio and field of view
                Camera cam = camera.GetComponent<Camera>();
                float aspect = (float)width / height;
                cam.aspect = aspect;

                // DJI Mini 3 Pro is specced at 82.1 deg diagonal FOV. Unity's
                // Camera.fieldOfView is vertical, so convert the diagonal spec to
                // the vertical FOV for the current aspect ratio (~46.2 deg at 16:9).
                // FpvCameraFov holds the number for everything else that needs it.
                cam.fieldOfView = FpvCameraFov.VerticalDeg(aspect);

                // The feed RT doubles as the stitch-capture source in
                // PyUniSharingFast, so it's needed regardless of screen style.
                cam.targetTexture = rt;

                // Pinned here rather than only on the prefab, because a scene that overrides the
                // Camera component would otherwise reintroduce them silently, and this is already
                // the one place that owns the FPV camera's render configuration.
                //
                // HDR: there is no post-processing on these cameras and the stitcher consumes
                // 8-bit BGR, so an FP16 intermediate buffer and its resolve per camera per render
                // buy nothing at all.
                //
                // stereoTargetEye: the prefab leaves this at Both, which is meaningless for a
                // camera that renders into a RenderTexture and risks the built-in XR path
                // treating the pass as stereo. None states the intent.
                cam.allowHDR = false;
                cam.stereoTargetEye = StereoTargetEyeMask.None;

                // Baked occlusion halves an FPV render in the scenes that have it (the culling and submission
                // of buildings and walkers no feed could see), and is wrong in a city it was not baked for.
                cam.useOcclusionCulling = ProceduralCityBuilder.OcclusionUsable;

                Transform droneParent = drone.transform.Find("DroneParent");
                bindings.Add(new DroneScreenBinding
                {
                    drone = drone,
                    screen = screen,
                    fpvCamera = cam,
                    fpvRenderer = cam.GetComponent<FPVCameraScript>(),
                    velocityControl = droneParent != null ? droneParent.GetComponent<VelocityControl>() : null,
                    attitude = droneParent != null ? droneParent.GetComponent<AttitudeAlgorithm>() : null,
                    feedIndex = -1,
                });
            }
            else if (realFeedSpawn)
            {
                // A real aircraft: no drone GameObject, no FPV camera, no VelocityControl. Binding
                // it anyway is what makes every screen style reachable on this path — with an empty
                // `bindings` list UpdateScreenPositions returns immediately, which is why the real
                // feeds used to be positioned by a push-driven style of their own. The per-drone
                // inputs come from `realFeeds[feedIndex]` instead, via the accessors.
                bindings.Add(new DroneScreenBinding
                {
                    drone = null,
                    screen = screen,
                    fpvCamera = null,
                    fpvRenderer = null,
                    velocityControl = null,
                    attitude = null,
                    feedIndex = droneNumber,
                });
            }
        }

        // Parallel to the real-feed bindings, and indexed by the same drone id ImageSharing reads
        // out of the feed blocks. Sized even on the sim path (to zero length) so a stray push
        // cannot land in a stale array.
        realFeeds = new RealFeedState[realFeedSpawn ? count : 0];

        // Place the screens based on the orientation of the drones
        UpdateScreenPositions();

        // Move the camera rig to the centre of the arena
        if (cameraRig != null && arena != null)
        {
            cameraRig.transform.position = arena.transform.position;
        }
    }

    // Update display parameters when screen style changes
    private void UpdateDisplayParameters()
    {
        switch (screenStyle)
        {
            case ScreenStyle.OUTER_CIRCLE:
                radius = outerCircleRadius;
                scale = outerCircleScale;
                offset = outerCircleOffset;
                lookAtOffset = outerCircleLookAtOffset;
                break;
            case ScreenStyle.INNER_CIRCLE:
                radius = innerCircleRadius;
                scale = innerCircleScale;
                offset = innerCircleOffset;
                lookAtOffset = innerCircleLookAtOffset;
                break;
            case ScreenStyle.BOTTOM_CIRCLE:
                radius = bottomCircleRadius;
                scale = bottomCircleScale;
                offset = bottomCircleOffset;
                lookAtOffset = bottomCircleLookAtOffset;
                break;
            case ScreenStyle.ROTATING_CIRCLE:
                radius = rotatingCircleRadius;
                scale = rotatingCircleScale;
                offset = rotatingCircleOffset;
                lookAtOffset = rotatingCircleLookAtOffset;
                break;
            case ScreenStyle.FORMATION_WALL:
                radius = formationWallRadius;
                scale = formationWallScale;
                offset = formationWallOffset;
                lookAtOffset = formationWallLookAtOffset;
                break;
            case ScreenStyle.FORMATION_MAP:
                radius = formationMapRadius;
                scale = formationMapScale;
                offset = formationMapOffset;
                lookAtOffset = formationMapLookAtOffset;
                break;
        }

        // The wall eases towards its cells, so a style change (or a radius/scale change that
        // moves every cell at once) must not be animated from wherever the screens happened
        // to be sitting under the previous layout.
        InvalidateFormationGrid();
    }

    // Get default parameters for a given screen style and send them to InterfaceManager
    public void SendDefaultParametersToInterfaceManager(ScreenStyle style)
    {
        // Get reference to InterfaceManager if not already set
        if (interfaceManager == null)
        {
            interfaceManager = GetComponent<InterfaceManager>();
        }

        if (interfaceManager == null)
        {
            Debug.LogWarning("InterfaceManager not found on this GameObject!");
            return;
        }

        float defaultRadius = 2.0f;
        float defaultScale = 1.0f;
        Vector3 defaultOffset = Vector3.zero;
        Vector3 defaultLookAtOffset = Vector3.zero;

        switch (style)
        {
            case ScreenStyle.OUTER_CIRCLE:
                defaultRadius = outerCircleRadius;
                defaultScale = outerCircleScale;
                defaultOffset = outerCircleOffset;
                defaultLookAtOffset = outerCircleLookAtOffset;
                break;
            case ScreenStyle.INNER_CIRCLE:
                defaultRadius = innerCircleRadius;
                defaultScale = innerCircleScale;
                defaultOffset = innerCircleOffset;
                defaultLookAtOffset = innerCircleLookAtOffset;
                break;
            case ScreenStyle.BOTTOM_CIRCLE:
                defaultRadius = bottomCircleRadius;
                defaultScale = bottomCircleScale;
                defaultOffset = bottomCircleOffset;
                defaultLookAtOffset = bottomCircleLookAtOffset;
                break;
            case ScreenStyle.ROTATING_CIRCLE:
                defaultRadius = rotatingCircleRadius;
                defaultScale = rotatingCircleScale;
                defaultOffset = rotatingCircleOffset;
                defaultLookAtOffset = rotatingCircleLookAtOffset;
                break;
            case ScreenStyle.FORMATION_WALL:
                defaultRadius = formationWallRadius;
                defaultScale = formationWallScale;
                defaultOffset = formationWallOffset;
                defaultLookAtOffset = formationWallLookAtOffset;
                break;
            case ScreenStyle.FORMATION_MAP:
                defaultRadius = formationMapRadius;
                defaultScale = formationMapScale;
                defaultOffset = formationMapOffset;
                defaultLookAtOffset = formationMapLookAtOffset;
                break;
        }

        // Call InterfaceManager to update its display parameters
        interfaceManager.UpdateDisplayParameters(defaultRadius, defaultScale, defaultOffset, defaultLookAtOffset);
    }

    // Update the position of the screens based on the drone orientation
    void UpdateScreenPositions()
    {
        if (bindings.Count == 0)
        {
            return;
        }

        // Per-frame, not per-drone: the gate depends only on the selected
        // attitude algorithm.
        bool boundaryGate = IsBoundaryGateActive();

        // Resolved before the grid solve, which reads it through IsFeedSuppressed.
        loneFeedScreen = FindLoneFeedScreen();

        // Advance every display-yaw filter once, before anything reads one.
        StepDisplayYawFilters();

        // The two grid styles are the ones whose placement is not a pure function of their own
        // drone — a cell index only means something relative to the rest of the visible set —
        // so the whole grid is solved once here, before any screen is placed.
        if (IsFormationGrid(screenStyle))
        {
            BuildFormationGridLayout();
        }

        // Sized before the loop below writes feedScreenVisible[i], not inside StepFeedRenders:
        // the placement loop runs first (and more often), so the arrays have to exist by now.
        EnsureFeedRenderArrays();

        for (int i = 0; i < bindings.Count; i++)
        {
            DroneScreenBinding binding = bindings[i];
            GameObject screen = binding.screen;
            if (screen == null)
            {
                continue;
            }

            // Hide the feed for any drone currently composited into the stitched
            // panorama (mirrors the BoundaryEstimate gate below). Applies to every
            // screen style. A destroyed drone also just hides its screen.
            //
            // NOTE for the feed throttle below: this runs before the visibility is recorded,
            // so a screen hidden here leaves the render schedule this frame.
            if (IsFeedSuppressed(binding))
            {
                screen.SetActive(false);
            }
            else
            {
                switch (screenStyle)
                {
                    case ScreenStyle.OFF:
                        // OFF leaves OUTER_CIRCLE's geometry in place (the defaults), so a lone
                        // feed goes where that layout would put it.
                        if (screen == loneFeedScreen) UpdateOuterCircleScreen(screen, binding, i, false);
                        else HideScreen(screen);
                        break;
                    case ScreenStyle.OUTER_CIRCLE:
                        UpdateOuterCircleScreen(screen, binding, i, boundaryGate && screen != loneFeedScreen);
                        break;
                    case ScreenStyle.FORMATION_WALL:
                        UpdateFormationWallScreen(screen, i);
                        break;
                    case ScreenStyle.FORMATION_MAP:
                        UpdateFormationMapScreen(screen, i);
                        break;
                    case ScreenStyle.INNER_CIRCLE:
                        UpdateInnerCircleScreen(screen, i);
                        break;
                    case ScreenStyle.BOTTOM_CIRCLE:
                        UpdateBottomCircleScreen(screen, i);
                        break;
                    case ScreenStyle.ROTATING_CIRCLE:
                        UpdateRotatingCircleScreen(screen, i);
                        break;
                }
            }

            // An FPV camera only needs to render while its feed screen is
            // visible; otherwise it would draw the full world every frame for
            // nothing. The stitch capture path (PyUniSharingFast) renders
            // disabled cameras on demand at its own send rate.
            //
            // Under the throttle the camera stays disabled either way and StepFeedRenders drives
            // it instead, so all this records is whether it is worth refreshing -- a screen
            // hidden above costs no render at all. The transition test re-phases a screen that
            // has just become visible into the stagger; see SeedFeedRenderTime for why it is
            // re-phased rather than simply made due.
            Camera cam = binding.fpvCamera;
            if (cam != null)
            {
                bool visible = screen.activeSelf;

                // The throttle needs the render gate to drive the camera manually. Without the
                // component there is nothing to drive it with, so disabling the camera would
                // leave that feed frozen forever rather than merely slow -- fall back to
                // Unity's own per-frame render instead. Only reachable on a drone prefab whose
                // FPV camera has no FPVCameraScript; DroneReduced has one.
                bool throttled = FeedRenderInterval() > 0f && binding.fpvRenderer != null;
                if (throttled)
                {
                    if (cam.enabled) cam.enabled = false;
                    if (visible && !feedScreenVisible[i]) SeedFeedRenderTime(i);
                    feedScreenVisible[i] = visible;
                }
                else if (cam.enabled != visible)
                {
                    cam.enabled = visible;
                }
            }
        }
    }

    // The feed refresh period in seconds, or 0 when the throttle is off (feedRenderHz <= 0),
    // in which case the FPV cameras are left `enabled` and Unity renders them every frame.
    private float FeedRenderInterval()
    {
        return feedRenderHz > 0f ? 1f / feedRenderHz : 0f;
    }

    /// <summary>
    /// Renders the visible feed screens' FPV cameras on a staggered fixed-rate schedule.
    /// </summary>
    /// <remarks>
    /// This is the project's main frame-rate lever. The pilot's eye cameras are culling-masked to
    /// the feed screens, so the FPV cameras are the only thing drawing the world at all and each
    /// one is a full pass over the city. Left `enabled` they redraw it at the headset's rate,
    /// which for a video feed is many times more often than anything can be seen.
    ///
    /// The stagger matters as much as the rate: refreshing every camera on the same frame costs
    /// the same average but arrives as a periodic spike, and a spike is what drops a frame in VR.
    /// Each camera gets a phase offset so the renders spread evenly across frames instead.
    ///
    /// Deliberately not applied to the stitch captures, which stay synchronised at `sendInterval`
    /// in PyUniSharingFast — spreading a triplet across frames would introduce exactly the
    /// capture skew MAX_CAPTURE_SKEW_S exists to reject. A drone that is both shown and stitched
    /// still renders once, via FPVCameraScript's frame stamp.
    ///
    /// Called from LateUpdate, and guarded on the frame like StepDisplayYawFilters, because
    /// UpdateScreenPositions runs more than once in some frames.
    ///
    /// A due slot does not always render. Three things can let it pass, and none of them moves
    /// the schedule, which advances by one interval either way -- so every screen keeps the
    /// phase SeedFeedRenderTime gave it and the stagger survives intact:
    ///
    ///  - **Already fresh.** The camera was rendered since this slot's previous due time, i.e.
    ///    the stitch capture refreshed it. A stitched drone's screen is shown whenever the
    ///    panorama is not, and the capture (sendInterval) and this schedule (feedRenderHz) run
    ///    at nearly the same period without being phase-locked, so the frame gate alone merged
    ///    them only when they happened to coincide: those drones rendered about twice per
    ///    interval. This is also why the views being stitched never depend on this schedule --
    ///    the capture renders them every send, and their slots here are simply always fresh.
    ///  - **Out of view.** Outside viewConeHalfAngleDeg of the pilot's head, a screen renders
    ///    on one slot in offViewDivisor. Since the schedule never stopped, a screen turning
    ///    into view is at most one interval from its next full-rate render.
    ///  - **Budget.** When the frame already holds as many FPV renders as the running average,
    ///    rounded up -- a frame the stitch capture has just filled -- a due in-view render waits
    ///    one frame. It is pushed back once at most, so it is never more than a frame late.
    /// </remarks>
    private void StepFeedRenders()
    {
        float interval = FeedRenderInterval();
        if (interval <= 0f || bindings.Count == 0) return;
        if (feedRenderFrame == Time.frameCount) return;
        feedRenderFrame = Time.frameCount;

        EnsureFeedRenderArrays();

        int offViewDivisor = OffViewDivisor();
        // The running average itself, rounded up: at 72 Hz that is 3, exactly what a STABSTITCH
        // capture frame already holds, so its frame takes no feed render at all and the next
        // frames absorb them. Deferral is once only, so nothing is ever more than a frame late.
        int budget = Mathf.Max(2, Mathf.CeilToInt(rendersPerFrameEma));

        for (int i = 0; i < bindings.Count; i++)
        {
            if (!feedScreenVisible[i]) continue;
            FPVCameraScript renderer = bindings[i].fpvRenderer;
            if (renderer == null) continue;   // real feed, or a drone with no gimbal driver

            if (Time.time < nextFeedRenderTime[i]) continue;

            // Rendered within this slot's interval by something other than this schedule. Its own
            // last render also lands after the previous due time (up to a frame late), so the
            // window test alone would skip every other slot and halve the feed rate.
            float lastRender = renderer.LastRenderTime;
            bool fresh = lastRender > nextFeedRenderTime[i] - interval && lastRender > lastFeedRenderTime[i];
            bool inView = offViewDivisor <= 1 || IsInPilotView(bindings[i].screen);
            bool skipOffView = false;
            if (inView)
            {
                offViewSlots[i] = 0;
            }
            else
            {
                skipOffView = offViewSlots[i] % offViewDivisor != 0;
                offViewSlots[i]++;
            }

            if (!fresh && !skipOffView)
            {
                // In-view slots only: an off-view render is rare already, and deferring it would
                // cost it its turn in the 1-in-offViewDivisor count on the next frame.
                if (levelFeedRenders && inView && !feedRenderDeferred[i] && FPVCameraScript.RendersThisFrame >= budget)
                {
                    feedRenderDeferred[i] = true;
                    continue;   // schedule not advanced: this slot is still due next frame
                }
                if (renderer.EnsureRenderedThisFrame()) lastFeedRenderTime[i] = renderer.LastRenderTime;
            }
            feedRenderDeferred[i] = false;

            // Advance by whole intervals but never fall more than one behind, so a stall does
            // not cash out as a burst of catch-up renders. Same rule as PyUniSharingFast's
            // nextSendTime, for the same reason.
            nextFeedRenderTime[i] = Mathf.Max(nextFeedRenderTime[i] + interval, Time.time - interval);
        }

        // Renders per frame by every schedule, measured end of frame to end of frame, so it
        // includes the capture renders that ran in this frame's Update.
        long total = FPVCameraScript.TotalRenders;
        if (lastTotalRenders >= 0)
        {
            rendersPerFrameEma = Mathf.Lerp(rendersPerFrameEma, total - lastTotalRenders, 0.05f);
        }
        lastTotalRenders = total;
    }

    // How many due slots an off-view screen lets pass per render: 1 = gating off.
    private int OffViewDivisor()
    {
        if (offViewFeedRenderHz >= feedRenderHz) return 1;
        if (offViewFeedRenderHz <= 0f) return int.MaxValue;   // render once on leaving view, then freeze
        return Mathf.Max(1, Mathf.RoundToInt(feedRenderHz / offViewFeedRenderHz));
    }

    // Whether any part of the screen is within viewConeHalfAngleDeg of where the pilot's head
    // points. The screen counts from its nearest edge (its bounding circle), so a large screen
    // at the side is in view as soon as its edge is. With no headset rig everything is in view.
    private bool IsInPilotView(GameObject screen)
    {
        if (screen == null || viewConeHalfAngleDeg >= 180f) return true;
        Transform head = cameraRig != null ? cameraRig.centerEyeAnchor : null;
        if (head == null) return true;

        Vector3 toScreen = screen.transform.position - head.position;
        float distance = toScreen.magnitude;
        if (distance < 1e-3f) return true;

        Vector3 size = screen.transform.lossyScale;   // the quad is 1 x 1 in its own space
        float halfDiagonal = 0.5f * Mathf.Sqrt(size.x * size.x + size.y * size.y);
        float angularRadius = Mathf.Atan2(halfDiagonal, distance) * Mathf.Rad2Deg;
        return Vector3.Angle(head.forward, toScreen) - angularRadius <= viewConeHalfAngleDeg;
    }

    // Sized like the wall and display-yaw arrays: only when the binding count changes.
    private void EnsureFeedRenderArrays()
    {
        int n = bindings.Count;
        if (nextFeedRenderTime != null && nextFeedRenderTime.Length == n) return;

        nextFeedRenderTime = new float[n];
        feedScreenVisible = new bool[n];
        offViewSlots = new int[n];
        feedRenderDeferred = new bool[n];
        lastFeedRenderTime = new float[n];
        for (int i = 0; i < n; i++)
        {
            lastFeedRenderTime[i] = float.NegativeInfinity;
            SeedFeedRenderTime(i);
        }
    }

    // Schedules binding i's next render one fraction of an interval from now, the fraction
    // being its share of the fleet. That offset IS the stagger, and it is why this is used for
    // a screen that has just become visible as well as at spawn: seeding such a screen to
    // "due now" instead would fire it in the same frame as every other screen doing the same
    // -- on the first frame, all of them -- and from then on they would advance in lockstep,
    // which is the every-camera-on-one-frame spike the stagger exists to remove.
    //
    // The cost is that a re-shown screen waits up to one interval (33 ms at the default) before
    // its first render. Its RenderTexture still holds its last frame meanwhile, which for the
    // usual case -- a drone leaving the stitched set as the panorama drops it -- was rendered
    // milliseconds ago by the capture path.
    private void SeedFeedRenderTime(int i)
    {
        int n = bindings.Count;
        float interval = FeedRenderInterval();
        nextFeedRenderTime[i] = n > 0 ? Time.time + interval * i / n : Time.time;
    }

    private void HideScreen(GameObject screen)
    {
        screen.SetActive(false);
    }

    // A feed is suppressed when its drone is gone, or when that drone is currently
    // composited into the stitched panorama. Shared by the placement loop and by
    // BuildFormationGridLayout: the grid is only non-overlapping if it is solved over
    // exactly the set of screens that is about to be shown.
    private bool IsFeedSuppressed(DroneScreenBinding binding)
    {
        // The only feed left is never hidden into the panorama: Python needs two views (PLANAR)
        // or three to stitch at all, so whatever the curved screen shows is a stale frame.
        if (loneFeedScreen != null && binding.screen == loneFeedScreen)
        {
            return false;
        }

        // A real feed's equivalent of "its drone is gone" is "its frames stopped arriving". Without
        // this the last frame of a drone that dropped out would sit frozen in the layout for the
        // rest of the session, indistinguishable from a live one. Then the same panorama test as a
        // sim drone gets, against the id-keyed set: ImageSharing does composite real feeds into the
        // panorama (PublishStitchBlocks), so hideStitchedDroneScreens has to reach them too.
        if (binding.IsRealFeed)
        {
            return !TryGetFeed(binding, out _)
                || (stitchedFeedsToHide.Count > 0 && stitchedFeedsToHide.Contains(binding.feedIndex));
        }

        return binding.drone == null
            || (stitchedDronesToHide.Count > 0 && stitchedDronesToHide.Contains(binding.drone));
    }

    // The screen of the only drone still flying, or null while zero or two or more are.
    // That feed is always shown: no stitched-hide, no boundary gate, and a place even under
    // OFF — the pilot's only picture is the drone itself. Counted over the bindings rather
    // than via SwarmRegistry.TryGetLoneDrone so it covers real feeds too, where "flying" is
    // "still streaming"; for sim drones the two agree, as every drone gets a binding.
    private GameObject loneFeedScreen;

    private GameObject FindLoneFeedScreen()
    {
        GameObject lone = null;
        for (int i = 0; i < bindings.Count; i++)
        {
            DroneScreenBinding binding = bindings[i];
            if (binding.screen == null) continue;

            bool alive = binding.IsRealFeed
                ? TryGetFeed(binding, out _)
                : binding.drone != null
                  && (binding.velocityControl == null || binding.velocityControl.State == null
                      || binding.velocityControl.State.IsAlive);
            if (!alive) continue;
            if (lone != null) return null;
            lone = binding.screen;
        }
        return lone;
    }

    // The convex-hull attitude modes are the only ones that populate
    // BoundaryEstimate; under NONE/SIMPLE it stays false for every drone. The
    // OUTER_CIRCLE feed gate must therefore only consult the flag when a hull
    // mode is active, otherwise it would hide every feed. Defaults to false (show
    // all feeds) when the SwarmManager can't be resolved.
    private bool IsBoundaryGateActive()
    {
        SwarmManager sm = swarmManager != null ? swarmManager : SwarmManager.Instance;
        if (sm == null)
        {
            return false;
        }
        SwarmManager.AttitudeAlgorithm algo = sm.GetSelectedAttitudeAlgorithm();
        return algo == SwarmManager.AttitudeAlgorithm.LOCAL_CONVEXHULL
            || algo == SwarmManager.AttitudeAlgorithm.GLOBAL_CONVEXHULL;
    }

    private void UpdateOuterCircleScreen(GameObject screen, DroneScreenBinding binding, int index, bool boundaryGate)
    {
        // Hide interior (non-boundary) drones — but only when an attitude hull
        // algorithm is actually computing BoundaryEstimate. Under attitude modes
        // NONE/SIMPLE the flag is never set (stays false for every drone), so
        // gating on it would blank all feeds — e.g. a lone drone that fell back to
        // OUTER_CIRCLE because its single feed couldn't stitch would show nothing.
        // BoundaryFeedReady additionally holds a newly promoted drone's screen back
        // until it has turned onto its outward heading.
        if (boundaryGate && binding.attitude != null && !binding.attitude.BoundaryFeedReady)
        {
            screen.SetActive(false);
            return;
        }

        // Get the drone's yaw — a sim drone's StateFinder or a real aircraft's feed heading, filtered
        // so this screen's arc position stays in phase with the imagery it carries.
        if (!TryGetDisplayYawRad(index, out float radians) || arena == null)
        {
            screen.SetActive(false);
            return;
        }

        // Calculate the position on outer circle
        float x = arena.transform.position.x + radius * Mathf.Cos(radians);
        float z = arena.transform.position.z + radius * Mathf.Sin(radians);
        float y = arena.transform.position.y + offset.y;

        // Position and rotate the screen
        screen.transform.position = new Vector3(x, y, z);
        screen.transform.LookAt(arena.transform.position + lookAtOffset);
        screen.transform.Rotate(0, 180f, 0); // Face outward
        screen.SetActive(true);
    }

    // --- FORMATION_WALL / FORMATION_MAP --------------------------------------
    // OUTER_CIRCLE reads one number per drone (its yaw) and needs nothing else, because in
    // the radially-outward ring the yaws are spread around the circle and therefore already
    // separate the screens. Under a shared heading — SwarmPlaneController's vertical wall, or
    // a nadir formation — every yaw is the same number and every screen lands on the same
    // arc position. These two styles keep yaw as the thing that aims the display and take the
    // *separation* from the drones' relative positions in the formation instead.
    //
    // Deliberately naive: the drones are ranked into a grid rather than placed at scaled-down
    // copies of their true in-plane coordinates. A proportional mapping preserves the
    // formation's shape but guarantees nothing about spacing — two drones a metre apart in a
    // 40 m wall would still overlap — whereas ranking gives non-overlap by construction and
    // still preserves the reading that matters ("that feed is the drone up and to the left").
    //
    // They share every step of that construction and differ in exactly three places, all of
    // which follow from what the drones are looking at:
    //
    //  - **The frame.** The wall ranks in the swarming plane (SwarmPlaneController.GetPlaneAxes,
    //    the same basis the planar centre-drone rule uses) and hangs at the circular mean of the
    //    drones' yaws. The map ranks in the *ground* plane and hangs at the pilot's own body
    //    heading. In nadir the swarm plane is horizontal, so GetPlaneAxes degenerates to the
    //    world (X, Z) pair and the wall's circular mean is whatever the attitude algorithm
    //    leaves behind — on a radially-outward ring the resultant collapses entirely and the
    //    azimuth is simply held. Body yaw has neither problem: it is always defined, and since
    //    it is where the pilot is facing (and what CalibrateToCentre aims the head at) the panel
    //    lands in front of them by construction rather than by luck.
    //  - **Which way is up.** The wall's rows are altitude, which needs no interpretation. The
    //    map's rows are distance along the pilot's heading, furthest ahead at the top — the
    //    formation's ground plan tilted up onto a vertical panel.
    //  - **Roll.** A nadir feed is already a map, drawn in its own drone's heading frame (with
    //    the gimbal at -90 the camera's up axis lands on the drone's forward, see
    //    FPVCameraScript). Adjacent feeds therefore show the same ground rotated differently the
    //    moment the headings disagree, and no amount of grid placement fixes that. The wall has
    //    no equivalent problem: its cameras look along the plane normal, where a shared heading
    //    already means a shared image frame.

    // Grid cell each binding occupies this frame, as offsets centred on the wall's own axis,
    // so a short bottom row ends up centred instead of left-aligned. Parallel to `bindings`;
    // wallPlaced[i] == false means "not in the visible set this frame".
    private float[] wallColOffset = new float[0];
    private float[] wallRowOffset = new float[0];
    private bool[] wallPlaced = new bool[0];

    // Eased screen positions, so a cell swap glides instead of teleporting.
    private Vector3[] wallSmoothedPos = new Vector3[0];
    private bool[] wallSmoothedValid = new bool[0];

    // --- Display-yaw filter ---------------------------------------------------------------------
    // Parallel to `bindings`, for the same reason the wall's cell arrays are: DroneScreenBinding is
    // a value type every accessor takes by copy, so per-binding state cannot live in it.
    //
    // What it fixes is a phase error, not just jitter. The circle styles place a screen at its own
    // drone's yaw, read raw off a 50 Hz physics value that the Rigidbody does not interpolate, while
    // the pixels inside that screen come from the FPV camera, which Slerps onto the same heading at
    // FPVCameraScript.smoothSpeed. The screen therefore led its own picture by about that time
    // constant, which is what makes a heading transient read as the screen sliding out from under
    // its view rather than the two moving together.
    private float[] displayYawFiltered = new float[0];
    private bool[] displayYawValid = new bool[0];
    // Frame the filters were last advanced on. UpdateScreenPositions is NOT called once per frame —
    // Update() calls it, and so do SpawnScreens, SetScreenStyle and the stitch-hide setters — so an
    // unguarded step would run two or three times in a frame and silently shorten the time constant.
    private int displayYawFrame = -1;

    // Feed-render schedule, parallel to `bindings`. nextFeedRenderTime carries each camera's
    // stagger phase (see EnsureFeedRenderArrays); feedScreenVisible is written by the placement
    // loop and read by StepFeedRenders, so a hidden screen costs no render. feedRenderFrame
    // guards the pass for the same reason displayYawFrame does — StepFeedRenders runs from
    // LateUpdate, but the visibility it reads is refreshed by every UpdateScreenPositions call.
    private float[] nextFeedRenderTime = new float[0];
    private bool[] feedScreenVisible = new bool[0];
    private int feedRenderFrame = -1;
    // Consecutive due slots a screen has spent outside the pilot's view (the off-view refresh
    // renders one in every offViewDivisor of them), and whether its current slot has already
    // been pushed back a frame by the per-frame render budget (see StepFeedRenders).
    private int[] offViewSlots = new int[0];
    private bool[] feedRenderDeferred = new bool[0];
    // Time.time of the last render this schedule itself issued for each screen, so a render by
    // the stitch capture can be told apart from the screen's own previous refresh.
    private float[] lastFeedRenderTime = new float[0];
    // Low-passed FPV renders per frame, by every schedule, and the running total it is measured
    // from. What the per-frame budget is sized against.
    private float rendersPerFrameEma = 3f;
    private long lastTotalRenders = -1;

    // FORMATION_MAP: per-screen roll in degrees about its own view axis, and the eased *cell*
    // offsets it glides through. The map eases in cell space rather than in world position
    // because its azimuth is the pilot's own heading — a world-space low-pass would let the
    // whole panel swing out of view during a turn and drift back afterwards, which is exactly
    // the motion the pilot is trying to fly against. Cell-space easing keeps the panel rigidly
    // in front of them and still makes a cell swap read as a swap rather than a teleport.
    private float[] wallRollDeg = new float[0];
    private float[] wallSmoothedCol = new float[0];
    private float[] wallSmoothedRow = new float[0];

    // Azimuth the wall is centred on, in the same negated-yaw convention as every other style
    // here (screen at radius * (cos a, sin a) around the arena centre).
    private float wallAnchorAzimuth = 0.0f;
    private bool wallAnchorInitialised = false;

    // Cell pitch, solved once per frame in BuildFormationGridLayout from the live screen size.
    private float wallAzimuthStep = 0.0f;
    private float wallRowStep = 0.0f;

    // Shortest circular-mean resultant the wall will read a shared heading out of, in [0, 1]. Below
    // it the yaws have effectively cancelled and both things derived from that mean — the wall's
    // azimuth and, where there is no SwarmPlaneController, its in-plane basis — are atan2(0, 0)
    // noise. That happens on a radially-outward ring, which is what OUTER_CIRCLE is for.
    private const float WallYawResultantMin = 0.05f;

    private struct WallEntry
    {
        public int binding;
        public float across;  // in-plane horizontal coordinate relative to the centroid, metres
        public float up;      // in-plane vertical coordinate relative to the centroid, metres
        public float rollDeg; // FORMATION_MAP: this feed's rotation away from the map frame
    }
    private readonly List<WallEntry> wallEntries = new List<WallEntry>();

    // Static so the sort takes no per-frame delegate allocation. Both fall back to the binding
    // index, which keeps two drones at identical coordinates from trading places every frame.
    private static readonly IComparer<WallEntry> ByUpDescending = Comparer<WallEntry>.Create(
        (a, b) =>
        {
            int c = b.up.CompareTo(a.up);
            return c != 0 ? c : a.binding.CompareTo(b.binding);
        });
    private static readonly IComparer<WallEntry> ByAcrossAscending = Comparer<WallEntry>.Create(
        (a, b) =>
        {
            int c = a.across.CompareTo(b.across);
            return c != 0 ? c : a.binding.CompareTo(b.binding);
        });

    private static bool IsFormationGrid(ScreenStyle style)
    {
        return style == ScreenStyle.FORMATION_WALL || style == ScreenStyle.FORMATION_MAP;
    }

    private void BuildFormationGridLayout()
    {
        EnsureWallArrays();
        for (int i = 0; i < wallPlaced.Length; i++)
        {
            wallPlaced[i] = false;
        }

        bool mapStyle = screenStyle == ScreenStyle.FORMATION_MAP;

        float mapFrameYawDeg = mapStyle ? PyUniSharingFast.BodyYawDegrees : 0.0f;

        wallEntries.Clear();
        Vector3 centroid = Vector3.zero;
        float yawSin = 0.0f;
        float yawCos = 0.0f;

        for (int i = 0; i < bindings.Count; i++)
        {
            DroneScreenBinding binding = bindings[i];
            if (binding.screen == null || IsFeedSuppressed(binding))
            {
                continue;
            }

            // Guarded, unlike the older styles: a drone with no ranking key contributes no cell, so
            // it costs its own screen rather than the whole layout. That is a sim drone with no
            // VelocityControl, or a real feed whose producer had no fix.
            //
            // Deliberately the RAW heading, where the circle styles take the filtered one. Two
            // independent reasons, both worth keeping: the grid styles never place a screen at a
            // per-drone yaw at all — they place at wallAnchorAzimuth plus a cell offset — so the
            // per-drone yaw only feeds the aggregate circular mean below and the tier-2 in-plane
            // basis, where filtering changes no screen's position and can only perturb the
            // aggregate. And that aggregate already has its own low-pass at formationWallSmoothTime,
            // a tuned number; stacking the display filter upstream of it would lengthen the wall's
            // swing by stealth. The tier-2 basis also has to agree with tier 1
            // (SwarmPlaneController.GetPlaneAxes), which is an unfiltered setpoint.
            if (!TryGetSamplePosition(binding, out Vector3 samplePosition)
                || !TryGetRawDisplayYawRad(binding, out float azimuth))
            {
                continue;
            }

            wallEntries.Add(new WallEntry { binding = i });
            centroid += samplePosition;

            // Only the wall aims itself with the swarm's own heading; the map takes the pilot's,
            // so skip the trig rather than accumulate a resultant nothing reads.
            if (!mapStyle)
            {
                yawSin += Mathf.Sin(azimuth);
                yawCos += Mathf.Cos(azimuth);
            }
        }

        int n = wallEntries.Count;
        if (n == 0)
        {
            return;
        }
        centroid /= n;

        // Resultant length of the yaw circular mean, in [0, 1]: 1 when every drone points the same
        // way, 0 when they cancel. Used twice below — for the wall's basis and for its azimuth —
        // and the same threshold decides both, since they fail together.
        float yawResultant = mapStyle ? 0.0f : Mathf.Sqrt(yawSin * yawSin + yawCos * yawCos) / n;

        // The frame the grid is ranked in. Resolved HERE, after the accumulation loop rather than
        // before it, because the wall's fallback basis is derived from the yaws that loop collects.
        // Nothing above needs it: the loop gathers positions and headings, and only the projection
        // below turns them into cells.
        //
        // `planeUp` is the horizontal heading direction in StateFinder's yaw convention
        // (forward == (sin yaw, 0, cos yaw)) and `planeRight` is 90 deg clockwise of it — the
        // same pair GetPlaneAxes returns for a vertical plane, so the shared ranking below reads
        // `up` as "ahead" and `across` as "to starboard" without knowing which style it is in.
        Vector3 planeRight, planeUp;
        if (mapStyle)
        {
            // FORMATION_MAP builds its own frame from the pilot's body heading rather than asking
            // GetPlaneAxes, even though the swarm plane is horizontal in nadir and GetPlaneAxes
            // would answer: that answer is the fixed world (X, Z) pair, which ranks the formation
            // north-up and leaves the map's "ahead" meaning nothing to the pilot.
            float yawRad = mapFrameYawDeg * Mathf.Deg2Rad;
            planeUp = new Vector3(Mathf.Sin(yawRad), 0.0f, Mathf.Cos(yawRad));
            planeRight = new Vector3(Mathf.Cos(yawRad), 0.0f, -Mathf.Sin(yawRad));
        }
        else if (SwarmPlaneController.Instance != null)
        {
            // Tier 1, and first because it is exact: the plane is a setpoint the controller owns, so
            // it is right even before the drones have converged on it.
            SwarmPlaneController.Instance.GetPlaneAxes(out planeRight, out planeUp);
        }
        else
        {
            // Tier 2, for any scene with no SwarmPlaneController — every real-drone scene, since the
            // DJI scene contains no swarm at all. The style is contracted to a VERTICAL plane
            // (nadir formations get FORMATION_MAP), and for a vertical plane GetPlaneAxes reduces to
            // "up is world up, right is the horizontal perpendicular to the normal". The normal's
            // horizontal direction is just the shared heading — the drones face the facade — which
            // is the circular mean already accumulated above. So the basis needs no plane, no fit of
            // the camera positions, and nothing added to the wire.
            //
            // Deliberately not the plane PLANAR derives (PlanarStitcher._plane_from_formation): that
            // one has to be metrically right to build homographies, whereas ranking drones into
            // cells needs only the two axes, and re-deriving it here would be a third copy of a rule
            // that must agree with the other two.
            //
            // The normal is the mean heading DIRECTION, recovered from the accumulators rather than
            // re-summed: they hold sin/cos of the negated yaw (the display azimuth), and forward is
            // (sin yaw, 0, cos yaw), so forward ∝ (-yawSin, 0, yawCos). Its sign matches tier 1's,
            // where planeNormal is YawToForward(TargetYaw) — the heading itself, not its opposite —
            // so the two tiers rank columns the same way round rather than mirroring each other.
            Vector3 meanHeading = new Vector3(-yawSin, 0.0f, yawCos);
            if (yawResultant <= WallYawResultantMin
                || !SwarmPlaneController.PlaneAxesFromNormal(meanHeading, out planeRight, out planeUp))
            {
                // Tier 3. No plane and no usable heading — a radially-outward ring, where there is
                // no wall to aim at and OUTER_CIRCLE is the right style anyway.
                planeRight = Vector3.right;
                planeUp = Vector3.forward;
            }
        }

        // A rolled screen sweeps out more than its own width and height, so the cell it needs is
        // the axis-aligned bounding box of the rotated quad. Taken per entry and maxed rather
        // than from the largest |roll| in the set: the width term w|cos d| + h|sin d| peaks at
        // atan(h/w), not at the largest angle, so the biggest roll is not always the widest cell.
        float rolledWidth = (float)width / height * scale;
        float rolledHeight = scale;

        float minAcross = float.MaxValue, maxAcross = float.MinValue;
        float minUp = float.MaxValue, maxUp = float.MinValue;
        for (int k = 0; k < n; k++)
        {
            WallEntry entry = wallEntries[k];
            // Present by construction: the accumulation loop only admitted entries whose position
            // resolved, and it summed the same values into the centroid these are measured against.
            TryGetSamplePosition(bindings[entry.binding], out Vector3 samplePosition);
            Vector3 rel = samplePosition - centroid;
            entry.across = Vector3.Dot(rel, planeRight);
            entry.up = Vector3.Dot(rel, planeUp);

            if (mapStyle && formationMapRollScreens)
            {
                // How far this feed's imagery is turned away from the map frame.
                entry.rollDeg = Mathf.DeltaAngle(mapFrameYawDeg, SampleYawDeg(bindings[entry.binding]));

                float c = Mathf.Abs(Mathf.Cos(entry.rollDeg * Mathf.Deg2Rad));
                float s = Mathf.Abs(Mathf.Sin(entry.rollDeg * Mathf.Deg2Rad));
                float w = (float)width / height * scale;
                rolledWidth = Mathf.Max(rolledWidth, w * c + scale * s);
                rolledHeight = Mathf.Max(rolledHeight, w * s + scale * c);
            }

            wallEntries[k] = entry;

            if (entry.across < minAcross) minAcross = entry.across;
            if (entry.across > maxAcross) maxAcross = entry.across;
            if (entry.up < minUp) minUp = entry.up;
            if (entry.up > maxUp) maxUp = entry.up;
        }

        if (mapStyle)
        {
            // Snapped, not eased. The map's azimuth is the pilot's own heading, so easing it is
            // easing the panel away from wherever they are looking; the glide that a cell swap
            // needs is applied to the cell offsets instead (see UpdateFormationMapScreen).
            // Negated to match the display frame every style here places screens in — a screen at
            // azimuth -yaw is what CalibrateToCentre aims the head at for that same yaw.
            wallAnchorAzimuth = WrapPi(-mapFrameYawDeg * Mathf.Deg2Rad);
            wallAnchorInitialised = true;
        }
        else
        {
            // Circular mean, not a plain average: the latter tears at the +/-pi wrap, which is
            // exactly where a wall flown on a northerly heading sits. When the yaws cancel out —
            // a radially-outward ring, where this style has nothing useful to say anyway and
            // OUTER_CIRCLE is the right choice — the resultant collapses and we hold the previous
            // azimuth rather than snapping the wall to atan2(0, 0) == 0. The same threshold gates
            // the basis above, since a collapsed resultant fails both for the same reason.
            if (yawResultant > WallYawResultantMin)
            {
                float target = Mathf.Atan2(yawSin, yawCos);
                if (!wallAnchorInitialised)
                {
                    wallAnchorAzimuth = target;
                    wallAnchorInitialised = true;
                }
                else
                {
                    wallAnchorAzimuth = WrapPi(
                        wallAnchorAzimuth + WallSmoothAlpha() * WrapPi(target - wallAnchorAzimuth));
                }
            }
        }

        // Non-overlap is geometric rather than a heuristic: the column pitch is the angle whose
        // chord at `radius` is one padded screen width, and the row pitch one padded screen
        // height. Recomputed every frame from the live scale so it keeps holding while the
        // operator drags the scale slider. Screens wider than the wall's own diameter can't be
        // separated at all — the clamp caps the pitch at 180 deg rather than producing NaN.
        float padding = Mathf.Max(1.0f, formationWallPadding);
        float cellWidth = rolledWidth * padding;
        float cellHeight = rolledHeight * padding;
        float r = Mathf.Max(0.01f, radius);
        wallAzimuthStep = 2.0f * Mathf.Asin(Mathf.Clamp(cellWidth / (2.0f * r), 0.0f, 1.0f));
        wallRowStep = cellHeight;

        int columns = formationWallColumns > 0
            ? Mathf.Min(formationWallColumns, n)
            : AutoColumnCount(n, maxAcross - minAcross, maxUp - minUp);

        // Bound how far around the pilot the wall may wrap. A formation eight drones wide asks
        // for eight columns, which at ~20 deg of pitch is 142 deg of azimuth — the outermost
        // feeds end up beside the pilot's ears, and unlike the OUTER_CIRCLE ring (where a screen
        // behind you means a drone behind you) that placement carries no information, it is just
        // where the grid ran out of room. Overflow goes into extra rows instead, which stay in
        // front. Honoured for an explicit column count too: the operator is choosing the shape
        // of the grid, not asking for screens they cannot see.
        if (wallAzimuthStep > 1e-4f && formationWallMaxSpanDeg > 0.0f)
        {
            int spanLimit = 1 + Mathf.FloorToInt(formationWallMaxSpanDeg * Mathf.Deg2Rad / wallAzimuthStep);
            columns = Mathf.Min(columns, Mathf.Max(1, spanLimit));
        }

        int rows = Mathf.CeilToInt(n / (float)columns);

        // Rank into rows top-down, then each row left-to-right. Two sorts rather than one
        // composite key: banding by rank keeps the rows exactly `columns` wide (so the cell
        // pitch is all that non-overlap depends on), where banding by a coordinate threshold
        // would let an unevenly spread formation pile six drones into one row.
        wallEntries.Sort(0, n, ByUpDescending);
        for (int row = 0; row < rows; row++)
        {
            int start = row * columns;
            int count = Mathf.Min(columns, n - start);
            if (count <= 0)
            {
                break;
            }

            wallEntries.Sort(start, count, ByAcrossAscending);
            for (int c = 0; c < count; c++)
            {
                int b = wallEntries[start + c].binding;
                wallColOffset[b] = c - (count - 1) * 0.5f;
                wallRowOffset[b] = (rows - 1) * 0.5f - row;
                wallRollDeg[b] = wallEntries[start + c].rollDeg;
                wallPlaced[b] = true;
            }
        }
    }

    private void UpdateFormationWallScreen(GameObject screen, int index)
    {
        if (arena == null || index >= wallPlaced.Length || !wallPlaced[index])
        {
            screen.SetActive(false);
            if (index < wallSmoothedValid.Length)
            {
                wallSmoothedValid[index] = false;
            }
            return;
        }

        float azimuth = wallAnchorAzimuth + wallColOffset[index] * wallAzimuthStep;
        float r = Mathf.Max(0.01f, radius);
        Vector3 target = new Vector3(
            arena.transform.position.x + r * Mathf.Cos(azimuth),
            arena.transform.position.y + offset.y + wallRowOffset[index] * wallRowStep,
            arena.transform.position.z + r * Mathf.Sin(azimuth));

        // Cells are re-ranked from live positions, so two drones crossing over in the formation
        // swap cells. Easing between cells makes that read as a swap rather than a teleport,
        // and the crossing is the only thing that ever puts two screens on top of each other.
        if (!wallSmoothedValid[index])
        {
            wallSmoothedPos[index] = target;
            wallSmoothedValid[index] = true;
        }
        else
        {
            wallSmoothedPos[index] = Vector3.Lerp(wallSmoothedPos[index], target, WallSmoothAlpha());
        }

        // Aimed at the wall's own vertical centre, not at the arena origin the single-row styles
        // use. With rows stacked either side of `offset.y`, aiming everything at the origin tilts
        // the whole grid down by however far the wall was raised; aiming at its centre keeps the
        // tilt symmetric, so the top row leans down and the bottom row up by the same amount.
        // `lookAtOffset` is still the operator's control on top of that.
        Vector3 aim = arena.transform.position + lookAtOffset;
        aim.y += offset.y;

        screen.transform.position = wallSmoothedPos[index];
        screen.transform.LookAt(aim);
        screen.transform.Rotate(0, 180f, 0); // textured face towards the pilot, as OUTER_CIRCLE
        screen.SetActive(true);
    }

    // FORMATION_MAP. Same cell geometry as the wall; the differences are that the azimuth is the
    // pilot's own (so the easing moves to cell space, see wallSmoothedCol) and that the screen is
    // rolled to put its imagery in the map's frame.
    private void UpdateFormationMapScreen(GameObject screen, int index)
    {
        if (arena == null || index >= wallPlaced.Length || !wallPlaced[index])
        {
            screen.SetActive(false);
            if (index < wallSmoothedValid.Length)
            {
                wallSmoothedValid[index] = false;
            }
            return;
        }

        if (!wallSmoothedValid[index])
        {
            wallSmoothedCol[index] = wallColOffset[index];
            wallSmoothedRow[index] = wallRowOffset[index];
            wallSmoothedValid[index] = true;
        }
        else
        {
            float alpha = WallSmoothAlpha();
            wallSmoothedCol[index] += alpha * (wallColOffset[index] - wallSmoothedCol[index]);
            wallSmoothedRow[index] += alpha * (wallRowOffset[index] - wallSmoothedRow[index]);
        }

        // Column offsets are *subtracted*, unlike FORMATION_WALL, so that a drone further to
        // starboard lands further to the pilot's right. In this display frame azimuth increases
        // to the pilot's LEFT: a screen sits at world offset r(cos a, 0, sin a) with a = -yaw,
        // and the head faces a == -bodyYaw (CalibrateToCentre aims it there), so the pilot's
        // right-hand direction is -d/da of that circle. OUTER_CIRCLE is the proof rather than
        // the theory: a drone yawed clockwise of the view centre gets the more negative azimuth
        // and does appear to the pilot's right, which is the whole point of the style.
        //
        // A mirrored map is not a cosmetic complaint — "the obstacle is on the right of the
        // mosaic" has to mean the pilot's right or the display is worse than no display.
        float azimuth = wallAnchorAzimuth - wallSmoothedCol[index] * wallAzimuthStep;
        float r = Mathf.Max(0.01f, radius);
        screen.transform.position = new Vector3(
            arena.transform.position.x + r * Mathf.Cos(azimuth),
            arena.transform.position.y + offset.y + wallSmoothedRow[index] * wallRowStep,
            arena.transform.position.z + r * Mathf.Sin(azimuth));

        Vector3 aim = arena.transform.position + lookAtOffset;
        aim.y += offset.y;
        screen.transform.LookAt(aim);
        screen.transform.Rotate(0, 180f, 0); // textured face towards the pilot, as OUTER_CIRCLE

        // Roll the imagery into the map frame, about the screen's own view axis.
        //
        // Sign, derived rather than tuned: a nadir feed is a plan view in its drone's heading
        // frame, so a feature at bearing `b` (clockwise from the map frame's forward) is drawn at
        // `b - droneYaw` clockwise from image-up. The panel wants it at `b` clockwise from panel-
        // up, so the image must turn clockwise by `droneYaw - mapYaw` = wallRollDeg. After the
        // 180 flip the screen's local +Z points away from the pilot, and a positive rotation
        // about an axis pointing away from the viewer reads counter-clockwise in Unity's
        // left-handed convention (the same reason +90 of yaw takes forward onto right when seen
        // from above) — hence the negation. This is the one thing here that cannot be checked
        // without a headset: if the feeds come out counter-rotated, flip this sign, not the
        // ranking. Untick formationMapRollScreens to leave every screen upright.
        if (wallRollDeg[index] != 0.0f)
        {
            screen.transform.Rotate(0.0f, 0.0f, -wallRollDeg[index], Space.Self);
        }

        screen.SetActive(true);
    }

    // Shapes the grid like the formation instead of like a square, so the screens keep the
    // arrangement the pilot would see out of the window: a wall five drones wide and two tall
    // lays out 5x2, not the 4x3 a near-square grid would pick.
    //
    // Estimates the ROW count from the aspect and derives the columns from it, rather than the
    // other way round. Rows are the small number, so rounding it to an integer costs little,
    // whereas rounding the columns directly overshoots — a 5x2 wall reads as ratio 4, and
    // round(sqrt(10 * 4)) is 6 columns, which splits the ten drones 6/4 across rows that are
    // really 5 and 5. Rounding two rows and dividing recovers 5 exactly.
    //
    // The degenerate spreads answer themselves: a single horizontal line of drones asks for one
    // row of n columns and a vertical line for n rows of one, both of which are worth getting
    // right because a one-row wall is a perfectly ordinary formation.
    private static int AutoColumnCount(int n, float spreadAcross, float spreadUp)
    {
        if (n <= 1)
        {
            return 1;
        }
        if (spreadUp <= 1e-3f)
        {
            return n;      // one horizontal line
        }
        if (spreadAcross <= 1e-3f)
        {
            return 1;      // one vertical line
        }

        int rows = Mathf.Clamp(Mathf.RoundToInt(Mathf.Sqrt(n * spreadUp / spreadAcross)), 1, n);
        return Mathf.Clamp(Mathf.CeilToInt(n / (float)rows), 1, n);
    }

    // --- Source-agnostic per-drone accessors ---------------------------------
    // The layouts need exactly four things per drone, and each has two sources: a sim drone's
    // Transforms and components, or a real aircraft's shared-memory feed state. Every style reads
    // through these rather than off the binding fields, which is what makes the styles work
    // irrespective of where the feeds come from.

    // Azimuth this feed's screen sits at, radians, in the negated-yaw convention every circle
    // style here uses (screen at radius * (cos a, sin a) about the arena centre). False means the
    // drone has no heading to place it by, in which case the caller hides the screen — the older
    // styles used to dereference velocityControl.State unguarded and would throw on a real feed,
    // which has no VelocityControl at all.
    private bool TryGetRawDisplayYawRad(DroneScreenBinding binding, out float radians)
    {
        if (binding.IsRealFeed)
        {
            if (TryGetFeed(binding, out RealFeedState feed))
            {
                radians = -feed.yawDeg * Mathf.Deg2Rad;
                return true;
            }
            radians = 0.0f;
            return false;
        }

        StateFinder state = binding.velocityControl != null ? binding.velocityControl.State : null;
        if (state == null)
        {
            radians = 0.0f;
            return false;
        }
        radians = -state.Angles.y;
        return true;
    }

    // Filtered display yaw — what every style that places a screen AT its own drone's heading must
    // use, so the screen and the imagery inside it move together (see the displayYawFiltered
    // declaration). Takes an index rather than a binding because the filter state is parallel to
    // `bindings`, and is a pure read: StepDisplayYawFilters advances it once per frame.
    private bool TryGetDisplayYawRad(int index, out float radians)
    {
        if (index < 0 || index >= displayYawValid.Length || !displayYawValid[index])
        {
            radians = 0.0f;
            return false;
        }
        radians = displayYawFiltered[index];
        return true;
    }

    // World position the grid styles rank this feed by. Sim: the FPV camera rather than the
    // "Drone N" root, because it is what actually produces the feed and it is the transform
    // PyUniSharingFast measures its planar centre-drone selection from, so the wall's notion of
    // "centre of the formation" matches the panorama's. Real: the pose that arrived in the block
    // beside the pixels.
    //
    // False for a real feed whose producer had no fix (poseStatus == 0). There is no ranking key
    // then, so the feed costs its own screen rather than the layout — the same rule the planar
    // solve applies to an unposed block.
    private bool TryGetSamplePosition(DroneScreenBinding binding, out Vector3 position)
    {
        if (binding.IsRealFeed)
        {
            if (TryGetFeed(binding, out RealFeedState feed) && feed.hasPose)
            {
                position = feed.position;
                return true;
            }

            if (!warnedUnposedFeed)
            {
                warnedUnposedFeed = true;
                Debug.LogWarning(
                    "[ScreenSpawn] A real-drone feed carries no camera pose (poseStatus == 0), so " +
                    "it cannot be ranked into a formation grid and its screen is hidden. Publish " +
                    "poses from the producer (DJI_Swarm --image-stream-pose), or use a circle " +
                    "style, which needs only the heading.");
            }
            position = Vector3.zero;
            return false;
        }

        if (binding.fpvCamera != null)
        {
            position = binding.fpvCamera.transform.position;
            return true;
        }
        if (binding.drone != null)
        {
            position = binding.drone.transform.position;
            return true;
        }
        position = Vector3.zero;
        return false;
    }

    // Heading of the frame this feed's pixels were drawn in, degrees — what FORMATION_MAP's roll
    // has to undo. Sim: the FPV camera, for the same reason TryGetSamplePosition uses it, and
    // because the camera Slerps toward the drone heading (FPVCameraScript), so during a turn the
    // body has already moved on from what the frame shows.
    private float SampleYawDeg(DroneScreenBinding binding)
    {
        if (binding.IsRealFeed)
        {
            return TryGetFeed(binding, out RealFeedState feed) ? feed.yawDeg : 0.0f;
        }
        if (binding.fpvCamera != null)
        {
            return binding.fpvCamera.transform.eulerAngles.y;
        }
        return binding.velocityControl != null && binding.velocityControl.State != null
            ? binding.velocityControl.State.Angles.y * Mathf.Rad2Deg
            : 0.0f;
    }

    // A real feed's state, if it has ever carried a frame and that frame is still live. Staleness
    // is checked here rather than only in IsFeedSuppressed so that no accessor can hand a layout
    // the position or heading of a drone that stopped streaming.
    private bool TryGetFeed(DroneScreenBinding binding, out RealFeedState feed)
    {
        int i = binding.feedIndex;
        if (i < 0 || i >= realFeeds.Length || !realFeeds[i].hasFrame
            || Time.time - realFeeds[i].lastUpdateTime > realFeedTimeout)
        {
            feed = default;
            return false;
        }
        feed = realFeeds[i];
        return true;
    }

    private void EnsureWallArrays()
    {
        if (wallPlaced.Length == bindings.Count)
        {
            return;
        }

        wallColOffset = new float[bindings.Count];
        wallRowOffset = new float[bindings.Count];
        wallPlaced = new bool[bindings.Count];
        wallSmoothedPos = new Vector3[bindings.Count];
        wallSmoothedValid = new bool[bindings.Count];
        wallRollDeg = new float[bindings.Count];
        wallSmoothedCol = new float[bindings.Count];
        wallSmoothedRow = new float[bindings.Count];
    }

    // Frame-rate-independent exponential low-pass coefficient, matching the convention used by
    // SwarmPlaneController / AttitudeAlgorithm. Snaps outside play mode, where deltaTime is not
    // a meaningful step and an eased layout would simply never arrive.
    private float WallSmoothAlpha()
    {
        float dt = Time.deltaTime;
        if (!Application.isPlaying || formationWallSmoothTime <= 0.0f || dt <= 0.0f)
        {
            return 1.0f;
        }
        return 1.0f - Mathf.Exp(-dt / formationWallSmoothTime);
    }

    private void InvalidateFormationGrid()
    {
        wallAnchorInitialised = false;
        for (int i = 0; i < wallSmoothedValid.Length; i++)
        {
            wallSmoothedValid[i] = false;
        }
    }

    private void EnsureDisplayYawArrays()
    {
        if (displayYawValid.Length == bindings.Count)
        {
            return;
        }

        displayYawFiltered = new float[bindings.Count];
        displayYawValid = new bool[bindings.Count];
    }

    /// <summary>
    /// Advances every binding's display-yaw filter, once per frame, before anything is placed.
    /// A dedicated pass rather than filtering inside the accessor, for two reasons: it matches the
    /// "solve the whole layout, then place" shape the grid styles already use, and the accessors are
    /// called a varying number of times per frame from a varying number of call sites, which would
    /// make an accessor-side step advance at a rate nobody controls.
    /// </summary>
    private void StepDisplayYawFilters()
    {
        EnsureDisplayYawArrays();
        if (displayYawFrame == Time.frameCount)
        {
            return;
        }
        displayYawFrame = Time.frameCount;

        float alpha = DisplayYawSmoothAlpha();
        for (int i = 0; i < bindings.Count; i++)
        {
            if (!TryGetRawDisplayYawRad(bindings[i], out float raw))
            {
                // Forget the level rather than holding it. "No heading to read" is not the same
                // reading as "the heading has not changed" — a feed that drops out and comes back
                // must re-seed, not sweep back from wherever it was when it went quiet.
                displayYawValid[i] = false;
                continue;
            }

            if (!displayYawValid[i] || alpha >= 1.0f)
            {
                // Seeded, not ramped: a screen must not fly in from azimuth 0 on the frame it first
                // appears. Same rule as wallAnchorInitialised.
                displayYawFiltered[i] = raw;
                displayYawValid[i] = true;
            }
            else
            {
                // Circular, via the wrapped error: a plain lerp tears at the +/-pi seam, which is
                // exactly where a drone on a northerly heading sits. Same construction as the wall's
                // anchor azimuth and AttitudeAlgorithm's target-heading filter.
                displayYawFiltered[i] = WrapPi(
                    displayYawFiltered[i] + alpha * WrapPi(raw - displayYawFiltered[i]));
            }
        }
    }

    // Same convention and the same reasons as WallSmoothAlpha: frame-rate-independent, and snapping
    // outside play mode, where deltaTime is not a meaningful step.
    private float DisplayYawSmoothAlpha()
    {
        float dt = Time.deltaTime;
        if (!Application.isPlaying || displayYawSmoothTime <= 0.0f || dt <= 0.0f)
        {
            return 1.0f;
        }
        return 1.0f - Mathf.Exp(-dt / displayYawSmoothTime);
    }

    private static float WrapPi(float angle)
    {
        while (angle > Mathf.PI) angle -= 2f * Mathf.PI;
        while (angle < -Mathf.PI) angle += 2f * Mathf.PI;
        return angle;
    }

    private void UpdateInnerCircleScreen(GameObject screen, int index)
    {
        if (!TryGetDisplayYawRad(index, out float radians) || arena == null)
        {
            screen.SetActive(false);
            return;
        }

        // Calculate the position on inner circle
        float x = arena.transform.position.x + radius * Mathf.Cos(radians) + offset.x;
        float z = arena.transform.position.z + radius * Mathf.Sin(radians);
        float y = arena.transform.position.y + offset.y;

        // Position and rotate the screen
        screen.transform.position = new Vector3(x, y, z);
        screen.transform.LookAt(arena.transform.position + lookAtOffset);
        screen.SetActive(true);
    }

    // Update the bottom circle screen positions
    private void UpdateBottomCircleScreen(GameObject screen, int index)
    {
        if (!TryGetDisplayYawRad(index, out float radians) || arena == null)
        {
            screen.SetActive(false);
            return;
        }

        // Calculate the position on bottom circle
        float x = arena.transform.position.x + radius * Mathf.Cos(radians) + offset.x;
        float z = arena.transform.position.z + radius * Mathf.Sin(radians) + offset.z;
        float y = arena.transform.position.y + offset.y;

        // Position and rotate the screen
        screen.transform.position = new Vector3(x, y, z);
        screen.transform.LookAt(arena.transform.position + lookAtOffset + offset);
        if (invertBottomScreen)
        {
            screen.transform.Rotate(0, 180f, 0); // Invert the screen
        }

        // If double view is true then find the screens where the relative position is in the positive x direction and reverse the direction
        if (doubleView)
        {
            Vector3 relativePos = screen.transform.position - (arena.transform.position + offset);
            if (relativePos.x > 0)
            {
                screen.transform.Rotate(0, 180f, 0); // Reverse the direction
            }
        }

        screen.SetActive(true);
    }

    private void UpdateRotatingCircleScreen(GameObject screen, int index)
    {
        if (cameraRig == null || arena == null
            || !TryGetDisplayYawRad(index, out float radians))
        {
            screen.SetActive(false);
            return;
        }

        // Calculate base position on inner circle
        float x = arena.transform.position.x + radius * Mathf.Cos(radians);
        float z = arena.transform.position.z + radius * Mathf.Sin(radians);
        float y = arena.transform.position.y + offset.y;
        Vector3 basePosition = new Vector3(x, y, z);

        // Get the player's forward direction (only using horizontal direction).
        // The OVRCameraRig transform is just the tracking-space origin and does not
        // rotate with the head, so read the head look direction from the HMD's
        // centre-eye anchor (falling back to the rig transform if unavailable).
        Transform headTransform = cameraRig.centerEyeAnchor != null
            ? cameraRig.centerEyeAnchor
            : cameraRig.transform;
        Vector3 playerForward = headTransform.forward;
        playerForward.y = 0; // Zero out vertical component
        playerForward.Normalize();

        // Offset the screen position in the player's forward direction
        Vector3 offsetPosition = basePosition + playerForward * rotatingCircleDistance;

        // Position and rotate the screen
        screen.transform.position = offsetPosition;
        screen.transform.LookAt(arena.transform.position + playerForward * rotatingCircleDistance + lookAtOffset);
        screen.SetActive(true);
    }

    // Update the positions of the screens based on the drone orientation
    void Update()
    {
        UpdateScreenPositions();
    }

    // The feed refresh runs in LateUpdate, after every Update has moved its drone and
    // FPVCameraScript has aimed its gimbal, so a camera is rendered from this frame's pose
    // rather than last frame's. It is also where Unity would have rendered these cameras
    // itself were they still `enabled`, so the throttle changes when they draw as little as
    // possible beyond how often.
    void LateUpdate()
    {
        StepFeedRenders();
    }

    void OnValidate()
    {
        // Only update display parameters if the screen style changed
        if (screenStyle != previousScreenStyle)
        {
            previousScreenStyle = screenStyle;
            UpdateDisplayParameters();
        }
        UpdateScreenScale();
    }

    // Called when InterfaceManager parameters change
    public void OnInterfaceParamsChanged()
    {
        // InterfaceManager has just pushed its configured style straight into `screenStyle`,
        // which wipes any fallback substitution — re-apply it before the change detection
        // below, so editing an unrelated inspector field while the panorama is hidden
        // doesn't blank the feeds until the next panorama transition.
        screenStyle = ResolveScreenStyle(screenStyle);

        if (screenStyle != previousScreenStyle)
        {
            previousScreenStyle = screenStyle;
            UpdateDisplayParameters();
            
            // Send default parameters back to InterfaceManager
            SendDefaultParametersToInterfaceManager(screenStyle);
        }
        
        // Update screen scale when parameters change
        UpdateScreenScale();
        
        // Update screen positions if screens are already spawned
        UpdateScreenPositions();
    }

    // Update the parameters from the swarm manager
    void OnSwarmParamsChanged()
    {
        // Update the screen scales when swarm parameters change
        UpdateScreenScale();
    }

    // Update the scale of each screen with a factor
    public void UpdateScreenScale()
    {
        for (int i = 0; i < screens.Count; i++)
        {
            GameObject screen = screens[i];
            screen.transform.localScale = new Vector3((float)width / height, 1f, 1f) * scale;
        }
    }

    // Get the scale based on screen style
    public float GetScreenScale()
    {
        return scale;
    }

    // --- Panorama-quality fallback -------------------------------------------
    // Toggle the individual per-drone feed screens on/off as a fallback for when the
    // stitched panorama is judged bad, or the pilot switches it off (called by
    // PyUniSharingFast). Reuses the already-spawned screens; the normal
    // Update()/UpdateScreenPositions() loop then shows or hides the feeds.
    //
    // The caller's fallback style is a *substitute for a layout that shows nothing*,
    // not a layout of its own, so it only applies when the configured style is OFF.
    // Overwriting the style unconditionally loses the operator's choice (someone who
    // configured FORMATION_WALL asked for the feeds in a wall) and desyncs
    // InterfaceManager, whose inspector still reads the configured style: the feeds
    // come back in the caller's default layout when the panorama is toggled off, and
    // only recover once the style is nudged in the inspector and pushed down again.
    private ScreenStyle styleBeforeFallback = ScreenStyle.OFF;
    private ScreenStyle fallbackStyleWhenOff = ScreenStyle.OUTER_CIRCLE;
    private bool fallbackFeedsActive = false;

    public void ShowFallbackFeeds(bool on, ScreenStyle fallbackStyle)
    {
        if (on == fallbackFeedsActive)
        {
            return; // no change
        }

        if (!IsSpawned)
        {
            Debug.LogWarning("[ScreenSpawn] ShowFallbackFeeds called but no screens are spawned; cannot display individual feeds.");
        }

        if (on)
        {
            // Only read back in a scene with no InterfaceManager — see ConfiguredScreenStyle.
            styleBeforeFallback = screenStyle;
        }
        // Coerced at the one point AUTO can enter from outside: it is selectable in
        // PyUniSharingFast's inspector because the field is a ScreenStyle, but only
        // InterfaceManager can resolve it, and it holds OFF whenever this substitution is the
        // thing being asked for. Letting it through would park `screenStyle` on a value no
        // placement switch answers, freezing the feeds exactly when the fallback is meant to
        // reveal them.
        fallbackStyleWhenOff = fallbackStyle == ScreenStyle.AUTO ? ScreenStyle.OUTER_CIRCLE
                                                                 : fallbackStyle;
        fallbackFeedsActive = on;

        ScreenStyle wanted = ResolveScreenStyle(ConfiguredScreenStyle());
        bool layoutChanged = wanted != screenStyle;
        screenStyle = wanted;
        // Keep previousScreenStyle in sync so OnValidate doesn't fight us.
        previousScreenStyle = screenStyle;

        if (layoutChanged)
        {
            // Resets radius/scale/offset to the new style's defaults and restarts the
            // wall's easing — neither of which a fallback that kept the configured
            // layout has any business doing, since its screens are already in place.
            UpdateDisplayParameters();
            UpdateScreenScale();
        }
        UpdateScreenPositions();
    }

    // The style the operator configured. InterfaceManager owns it and pushes it into
    // `screenStyle` whenever its parameters change, so ask it rather than reading our own
    // field back: while a fallback substitution is in place `screenStyle` holds the
    // substitute. A snapshot taken when the fallback engaged is no better — it would undo a
    // style change made while it was active — so that snapshot is only the answer in a scene
    // with no InterfaceManager to ask.
    //
    // ResolvedScreenStyle rather than the raw field, because the configured style may be
    // AUTO and AUTO is not a layout: every switch here would fall through it and leave the
    // screens wherever they were, which reads as a fallback that half-engaged.
    private ScreenStyle ConfiguredScreenStyle()
    {
        if (interfaceManager == null)
        {
            interfaceManager = GetComponent<InterfaceManager>();
        }
        return interfaceManager != null ? interfaceManager.ResolvedScreenStyle : styleBeforeFallback;
    }

    // Configured style + the fallback substitution, which is the only thing that may
    // override it and only when it would show nothing at all.
    private ScreenStyle ResolveScreenStyle(ScreenStyle configured)
    {
        return fallbackFeedsActive && configured == ScreenStyle.OFF
            ? fallbackStyleWhenOff
            : configured;
    }
}