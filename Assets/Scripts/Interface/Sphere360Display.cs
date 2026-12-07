using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// <see cref="InterfaceManager.DisplayMode.SPHERE"/>: one drone carrying a 360 camera, shown on a sphere round the
/// pilot, the way the DJI Avata 360 and the Antigravity A1 show theirs in goggles (docs/single_drone_360_camera.md,
/// build B). A hidden camera at the drone renders a cube map at video rate; the pilot stays in the arena inside a
/// sphere that looks the cube up in each pixel's direction, so the head turns freely at the headset's rate inside the
/// latest cube. Points worth keeping:
/// <list type="bullet">
/// <item>The cube's faces stay aligned with the world whatever the camera's rotation (measured), so the display does
/// the turning: <see cref="DisplayToCity"/> takes a direction in the arena to a direction in the city. It includes the
/// display's 90 deg (a screen for world heading psi sits at display yaw psi + 90, as BodyYawCompass draws it).</item>
/// <item>The sphere's shader looks up by each eye's own view ray, so the view is mono and at infinity and leaning the
/// head changes nothing: turning only, as with any 360 video.</item>
/// <item>Physics runs at 50 Hz with no Rigidbody interpolation, so the camera's position and the drone's heading are
/// interpolated here (Unity's own scheme, one physics step behind), which leaves the flight untouched. The rig itself
/// is still turned in 50 Hz steps by PyUniSharingFast's lone-drone lock; the sphere takes each step back, so the city
/// turns at the interpolated rate and nothing judders on a 72 Hz display.</item>
/// <item>A cube RenderTexture must be a power of two: at any other size it fails to create, yet RenderToCubemap
/// still returns true and draws black. The size is therefore an enum, and creation is checked.</item>
/// <item>Each face counts as one FPV render in FPVCameraScript's counters (and so in _perf.csv's fpvRenders): a
/// 2048 cube costs about what ten feeds do, 6.9 ms of main thread in BlockShapedPatchCityWorld.</item>
/// <item>The sphere shows the products' live link, not the camera: each complete cube is resampled into one
/// equirectangular frame of <see cref="Settings.streamWidth"/> x half that (2048 x 1024, the Antigravity A1's "2K" live
/// view of the whole sphere, ~5.7 px/deg), box-filtered over each pixel (Sphere360Stream.shader), and the sphere
/// draws that frame. 0 shows the cube itself, as every run before 2026-11-18 did (18-36 px/deg).</item>
/// <item>Where the scene has a <see cref="CityLighting"/> (the scenic cities), the cube is shaded as the feeds are --
/// sun shadows, the sky the buildings hide, haze -- or the sphere would show the streets brighter and crisper than any
/// feed (2026-11-20, the user's call). CityLighting rebuilds positions from a 2D camera's depth and view basis, which
/// RenderToCubemap does not offer, so there each face is rendered as an ordinary 90 deg view into a 2D target and
/// copied into the cube (<see cref="RenderFacesLit"/>). Without one, RenderToCubemap as before.</item>
/// <item><see cref="Settings.preset"/> chooses the sphere's quality: the cube as SIMI flew it, the A1's 2K stream, or a
/// stream of a set width. The scenic scenes fly MatchedToScreens115 (as sharp as the feed screens at scale 1.15, since
/// 2026-11-27), and <see cref="Settings.cyclePresetKey"/> toggles it with MatchedToFeeds, which internal_4's sphere runs
/// flew. A switch rebuilds the cube and the stream.</item>
/// </list>
/// </summary>
[DefaultExecutionOrder(-100)]   // FixedUpdate before VelocityControl's: see RecordPhysicsStep
public class Sphere360Display : MonoBehaviour
{
    // Values spelled out: Unity serialises enum fields by integer.
    public enum CubeSize
    {
        Px1024 = 1024,
        Px2048 = 2048,
        Px4096 = 4096
    }

    public enum HeadingMode
    {
        TurnWithDrone = 0,
        WorldFixed = 1
    }

    /// <summary>
    /// Temporary (2026-11-20): the sphere qualities to fly back to back before one is chosen. The numbers in the
    /// comments are measured (2026-11-26, DisplayResolutionProbe + display_resolution.py, docs/single_drone_360_camera.md):
    /// the density of a direct render as sharp as what the eye buffer shows, in px per world degree. A feed screen
    /// measures 7.3 at scale 1.0 and 9.5 at 1.3; the arithmetic these presets were first sized by (a 22 px/deg
    /// headset) overstated the screens.
    /// </summary>
    public enum Preset
    {
        Custom = 0,           // cubeSize and streamWidth as set in the inspector
        CubeAsRendered = 1,   // SIMI's runs (internal_4, 2026-11-16): the 2048 cube shown directly; measured 16.1
        A1Stream2K = 2,       // the 2048 cube sent as a 2048x1024 stream: the A1's "2K" live view; measured 5.1
        MatchedToFeeds = 3,   // a 4096 cube sent as a 6016x3008 stream; measured 13.0, more than any screen (misnamed)
        MatchedToScreens10 = 4,   // a 4096 cube sent as a 3000x1500 stream: 7.3, as sharp as feed screens at scale 1.0
        MatchedToScreens13 = 5,   // a 4096 cube sent as a 4000x2000 stream: 9.4, as sharp as feed screens at scale 1.3
        MatchedToScreens115 = 6   // a 4096 cube sent as a 3472x1736 stream: as sharp as feed screens at scale 1.15 (3456 until 2026-12-02)
    }

    /// <summary>The cube size and stream width a preset stands for (Custom: the inspector's).</summary>
    public static (CubeSize cube, int streamWidth) PresetValues(Preset preset, CubeSize customCube, int customStream)
    {
        switch (preset)
        {
            case Preset.CubeAsRendered: return (CubeSize.Px2048, 0);
            case Preset.A1Stream2K: return (CubeSize.Px2048, 2048);
            // 360 x 16.7 px/deg = 6016; the 4096 cube (36-72 px/deg) so the resample has detail to filter down, where
            // the 2048 cube's 18 px/deg at its face centres would be magnified and soften it further.
            case Preset.MatchedToFeeds: return (CubeSize.Px4096, 6016);
            // Measured against the feed screens through Unity's eye buffer (2026-11-26): 3000 gives 7.3 px per world
            // degree to the screens' 7.3 at scale 1.0, 4000 gives 9.4 to their 9.5 at 1.3.
            case Preset.MatchedToScreens10: return (CubeSize.Px4096, 3000);
            case Preset.MatchedToScreens13: return (CubeSize.Px4096, 4000);
            // The screens' scale since 2026-11-27 (S15 Screen Width): the stream as sharp at the eye as a feed screen
            // at 1.15, measured the same way (docs/single_drone_360_camera.md). 3456 until 2026-12-02 (the runs of
            // 30 November and 1 December); 3472 since, the user's call: measured again through the eye the headset
            // logs (17.0 px/deg ahead), the width whose sharpness is nearest the screen's at the same 8 poses (median
            // ratio 1.00; 3456 gave 0.99, inside the measurement's ~3% repeatability). A run's session file and
            // display event give the width it flew.
            case Preset.MatchedToScreens115: return (CubeSize.Px4096, 3472);
            default: return (customCube, customStream);
        }
    }

    [Serializable]
    public class Settings
    {
        [Header("Sphere quality (P toggles MatchedToScreens115 and MatchedToFeeds)")]
        [Tooltip("Custom: cubeSize and streamWidth below. CubeAsRendered: the 2048 cube shown directly, as SIMI flew " +
                 "it on 2026-11-16 (18-22 px per world degree at the eye). A1Stream2K: the 2048 cube sent as the " +
                 "Antigravity A1's 2048x1024 live stream (5.7). MatchedToFeeds: a 4096 cube sent as a 6016x3008 " +
                 "stream (measured sharper than any feed screen, despite its name; internal_4's sphere runs of " +
                 "2026-11-25). MatchedToScreens10 / 115 / 13: 3000 / 3472 / 4000 wide streams, measured as sharp as " +
                 "feed screens at scale 1.0 / 1.15 / 1.3. Can be changed in Play: the cube and the stream are " +
                 "rebuilt, and the change is logged as a display event.")]
        public Preset preset = Preset.Custom;

        [Tooltip("Toggles MatchedToScreens115 and MatchedToFeeds in Play (from any other preset, to " +
                 "MatchedToScreens115), showing the preset's name in front of the pilot for a few seconds. None: no " +
                 "key. Not for a recorded trial: the run's files would hold more than one sphere.")]
        public KeyCode cyclePresetKey = KeyCode.P;

        [Tooltip("Edge of each cube face, in pixels, under the Custom preset. 2048 is ~18 px/deg at a face's centre " +
                 "against the headset's ~22, about as many pixels on a walker as a feed at scale 1.3 gives (the " +
                 "write-up's section 6.2). 4096 does not fit one frame at 72 Hz without splitFaces.")]
        public CubeSize cubeSize = CubeSize.Px2048;

        [Tooltip("Refreshes of the whole cube per second. 36 lands on every second frame at 72 fps (30 would land " +
                 "unevenly) and on every frame at the runtime's 36 fps half rate.")]
        [Range(1f, 72f)] public float refreshHz = 36f;

        [Tooltip("Render half the faces on one frame and the rest on the next, from the same position, so a refresh " +
                 "costs two half frames rather than one whole one. On by default: replaying a single-drone flight " +
                 "in the patch city on a 72 Hz grid, a 2048 cube took the main thread's p95 / p99 from 11.1 / 12.3 " +
                 "ms of the 13.9 ms frame to 6.9 / 7.9. The price is that the halves are a frame apart in time, " +
                 "which only a moving walker could show (~2 cm).")]
        public bool splitFaces = true;

        [Tooltip("TurnWithDrone: the view turns with the drone's heading, so the stick's forward stays in front of a " +
                 "seated pilot, as the single drone's screen does. WorldFixed: the city stays put in the room and the " +
                 "pilot turns their head to look where the drone flies; BodyYawCompass marks the heading. The " +
                 "calibrate key recentres either on the heading.")]
        public HeadingMode heading = HeadingMode.TurnWithDrone;

        [Tooltip("0: the whole sphere, as the products show it. Above 0: only a band this many degrees either side " +
                 "of the gimbal pitch is shown (23.1 is the feeds' half height), for comparing coverage with the " +
                 "swarm's ring of feeds. The recorder's scoring applies the same band.")]
        [Range(0f, 90f)] public float bandHalfDeg = 0f;

        [Tooltip("Width of the equirectangular live stream the sphere shows (height is half), under the Custom " +
                 "preset: what a 360 drone sends its goggles, rather than what its camera records. 2048 is the " +
                 "Antigravity A1's \"2K\" live view of the whole sphere, ~5.7 px/deg against the 2048 cube's 18-36 " +
                 "(docs/single_drone_360_camera.md). 0: the sphere shows the cube itself, as before 2026-11-18. " +
                 "Changing it (or the cube size) under Custom in Play rebuilds both, as a preset change does.")]
        [Range(0, 8192)] public int streamWidth = 2048;

        /// <summary>The cube size in force: the preset's, or <see cref="cubeSize"/> under Custom.</summary>
        public CubeSize EffectiveCubeSize => PresetValues(preset, cubeSize, streamWidth).cube;

        /// <summary>The stream width asked for: the preset's, or <see cref="streamWidth"/> under Custom.</summary>
        public int EffectiveStreamWidth => PresetValues(preset, cubeSize, streamWidth).streamWidth;
    }

    public const string ShaderName = "Swarm/Sphere 360 View";
    public const string StreamShaderName = "Hidden/Swarm/Sphere 360 Stream";
    private const int MinStreamWidth = 256;
    private const float MaxSphereRadius = 100f;
    private const int AllFaces = 63;
    // +X, -X, +Y then -Y, +Z, -Z: the two halves measured 3.8 and 3.6 ms of main thread in the patch city.
    private const int FirstHalf = 0b000111;
    private const int SecondHalf = 0b111000;

    /// <summary>True while a sphere is shown (read by ExperimentRecorder).</summary>
    public static bool Active { get; private set; }

    public static Sphere360Display Instance { get; private set; }

    /// <summary>
    /// Takes a direction in the arena (Unity world, where the head and the gaze are logged) to the direction in the
    /// city the sphere shows there.
    /// </summary>
    public static Quaternion DisplayToCity { get; private set; } = Quaternion.identity;

    /// <summary>
    /// The sphere's yaw in degrees: a direction at yaw theta in the arena shows the city at yaw theta - SphereYaw.
    /// _head.csv logs it, so the analysis can turn the head and the gaze into directions in the city.
    /// </summary>
    public static float SphereYawDegrees { get; private set; }

    /// <summary>The drone carrying the camera.</summary>
    public GameObject Drone { get; private set; }

    /// <summary>Where the cube now on the sphere was rendered from (valid once <see cref="HasRendered"/>).</summary>
    public Vector3 LastRenderPosition { get; private set; }

    public bool HasRendered { get; private set; }

    /// <summary>Complete cube refreshes so far.</summary>
    public long Refreshes { get; private set; }

    public Settings Config => settings;

    /// <summary>The cube's edge in pixels, or 0 before it exists.</summary>
    public int CubeEdge => cube != null ? cube.width : 0;

    /// <summary>The cube itself, for checks that read it back.</summary>
    public RenderTexture Cube => cube;

    /// <summary>The equirectangular live stream the sphere shows, or null when it shows the cube.</summary>
    public RenderTexture Stream => stream;

    /// <summary>The live stream's size in pixels, or 0 when the sphere shows the cube.</summary>
    public int StreamWidth => stream != null ? stream.width : 0;
    public int StreamHeight => stream != null ? stream.height : 0;

    /// <summary>The preset the cube and the stream were last built for (Settings.preset may be ahead by a frame).</summary>
    public Preset PresetInForce => builtPreset;

    /// <summary>Preset switches in Play so far (each rebuilds the cube and the stream).</summary>
    public int PresetSwitches { get; private set; }

    private Settings settings;
    private Preset builtPreset;
    private (CubeSize cube, int streamWidth) builtValues;
    private TMPro.TextMeshPro label;
    private float labelHideTime;
    private const float LabelSeconds = 4f;
    private Rigidbody body;
    private VelocityControl velocity;
    private FPVCameraScript fpvScript;
    private Camera cubeCamera;
    private RenderTexture cube;
    private RenderTexture faceTarget;   // the lit path's 2D target, one face at a time
    private RenderTexture faceFlipped;  // the same face turned the cube's way up, to copy from
    private RenderTexture stream;
    private Material streamMaterial;
    private GameObject sphere;
    private Material material;
    private OVRCameraRig rig;
    private GameObject arena;
    private CockpitRoom cockpitRoom;
    private readonly List<Camera> disabledFpvCameras = new List<Camera>();
    private readonly List<Renderer> hiddenArenaRenderers = new List<Renderer>();
    private readonly List<(Camera camera, CameraClearFlags flags, Color background)> clearedCameras =
        new List<(Camera, CameraClearFlags, Color)>();

    // The last two physics states (see RecordPhysicsStep) and what they interpolate to this frame.
    private bool havePrevious;
    private Vector3 previousPosition;
    private float previousHeadingDeg;
    private Vector3 position;
    private float headingDeg;

    private float lastRefreshTime = float.NegativeInfinity;
    private float smoothedFrameTime = 1f / 72f;
    private bool secondHalfDue;
    private Vector3 halfRenderPosition;
    private bool renderFailed;

    private int latchedCalibration = -1;
    private float worldFixedOffset;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStatics()
    {
        // Statics survive a Play session in the editor when domain reload is off.
        Active = false;
        Instance = null;
        DisplayToCity = Quaternion.identity;
        SphereYawDegrees = 0f;
    }

    /// <summary>
    /// Starts the display for the swarm InterfaceManager was handed, which should be one drone. Called once, from
    /// <see cref="InterfaceManager.SetSwarm"/>, straight after the drones are instantiated.
    /// </summary>
    public void Begin(List<GameObject> swarm, Settings config)
    {
        if (Active)
        {
            Debug.LogWarning("Sphere360Display: already showing a drone; ignoring a second Begin.", this);
            return;
        }
        settings = config ?? new Settings();

        Drone = null;
        if (swarm != null)
        {
            foreach (GameObject d in swarm)
            {
                if (d != null)
                {
                    Drone = d;
                    break;
                }
            }
        }
        if (Drone == null)
        {
            Debug.LogError("Sphere360Display: no drone to carry the 360 camera.", this);
            enabled = false;
            return;
        }
        if (swarm.Count != 1)
        {
            // InterfaceManager never hands it a swarm (swarmSpawn spawns one drone under SPHERE); a 360 camera is a
            // single-drone condition, so refuse rather than show one drone of many.
            Debug.LogError($"Sphere360Display: SPHERE is a one-drone display, but was handed {swarm.Count} drones. " +
                           "Not starting.", this);
            Drone = null;
            enabled = false;
            return;
        }

        Transform droneParent = Drone.transform.Find("DroneParent");
        Transform fpv = Drone.transform.Find("FPV");
        Camera fpvCamera = fpv != null ? fpv.GetComponent<Camera>() : null;
        body = droneParent != null ? droneParent.GetComponent<Rigidbody>() : null;
        velocity = droneParent != null ? droneParent.GetComponent<VelocityControl>() : null;
        fpvScript = fpv != null ? fpv.GetComponent<FPVCameraScript>() : null;
        if (body == null || velocity == null || fpvCamera == null)
        {
            Debug.LogError($"Sphere360Display: {Drone.name} lacks a DroneParent Rigidbody/VelocityControl or an FPV " +
                           "camera.", this);
            enabled = false;
            return;
        }

        CreateCubeCamera(fpvCamera);
        builtPreset = settings.preset;
        builtValues = PresetValues(settings.preset, settings.cubeSize, settings.streamWidth);
        if (!CreateCube()) return;
        CreateStream();
        DisableFeedCameras(swarm);
        TakeOverBackdrop();
        CreateSphere();

        PyUniSharingFast stitching = FindObjectOfType<PyUniSharingFast>();
        if (stitching != null && stitching.isActiveAndEnabled && stitching.StitchingEnabled)
        {
            Debug.LogWarning("Sphere360Display: stitching is on, but a lone drone gives the stitcher nothing. Untick " +
                             "PyUniSharingFast's enableImageWriting and enablePanoramaReading.", this);
        }

        Instance = this;
        Active = true;
        Debug.Log($"Sphere360Display: {Drone.name} carries {Describe()} at {settings.refreshHz:F0} Hz" +
                  $"{(settings.splitFaces ? ", split over two frames" : "")}, heading {settings.heading}" +
                  $"{(settings.bandHalfDeg > 0f ? $", band +-{settings.bandHalfDeg:F1} deg" : "")}" +
                  $"{(settings.cyclePresetKey != KeyCode.None ? $"; {settings.cyclePresetKey} cycles the presets" : "")}.",
                  this);
    }

    /// <summary>The preset, cube and stream in force, in words (the log and the label).</summary>
    private string Describe()
    {
        string shown = stream != null
            ? $"shown as a {StreamWidth}x{StreamHeight} live stream ({StreamWidth / 360f:F1} px/deg)"
            : "shown as rendered";
        return $"preset {builtPreset}: a {CubeEdge}-pixel cube {shown}";
    }

    private void CreateCubeCamera(Camera fpvCamera)
    {
        // CopyFrom brings the FPV camera's culling mask (the city, without the UI layer the sphere is on), its 2000 m
        // far clip (the landmarks stand 1.25-1.45 km out), its near clip and its skybox clear. Not its tag: the FPV
        // camera is tagged MainCamera, which PyUniSharingFast falls back to.
        cubeCamera = new GameObject("Camera360").AddComponent<Camera>();
        cubeCamera.CopyFrom(fpvCamera);
        cubeCamera.enabled = false;
        cubeCamera.targetTexture = null;
        cubeCamera.allowHDR = false;
        cubeCamera.allowMSAA = false;
        cubeCamera.stereoTargetEye = StereoTargetEyeMask.None;
        cubeCamera.useOcclusionCulling = ProceduralCityBuilder.OcclusionUsable;
        cubeCamera.transform.rotation = Quaternion.identity;
    }

    private bool CreateCube()
    {
        // Mips only where the cube is denser than the headset's ~22 px/deg, i.e. minified on the sphere: there they
        // stop it aliasing, as the feeds' mips do; at 2048 and below the sphere magnifies the cube and they would buy
        // nothing for their ~1 ms of GPU. A live stream always needs them, to filter the cube down to its resolution,
        // and makes them itself once per complete cube (PublishStream) rather than after each half.
        int size = (int)settings.EffectiveCubeSize;
        bool streaming = settings.EffectiveStreamWidth > 0;
        bool mips = size > 2048 || streaming;
        // The lit path fills the cube by copies, which never trigger automatic mips: it makes them in PublishStream.
        bool lit = CityLighting.Active != null;
        cube = new RenderTexture(size, size, 24)
        {
            name = "Sphere360Cube",
            dimension = TextureDimension.Cube,
            useMipMap = mips,
            autoGenerateMips = mips && !streaming && !lit,
            filterMode = mips ? FilterMode.Trilinear : FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp,
        };
        if (!cube.Create() || !cube.IsCreated())
        {
            Debug.LogError($"Sphere360Display: the {size}-pixel cube RenderTexture could not be created, so there is " +
                           "nothing to show. A cube must be a power of two.", this);
            enabled = false;
            return false;
        }
        return true;
    }

    /// <summary>
    /// The live stream's frame, when <see cref="Settings.streamWidth"/> asks for one: equirectangular, width x width/2,
    /// mipmapped (the sphere minifies it towards the poles, where its rows crowd together) and wrapping in u. Without
    /// the shader the sphere would show the full-resolution cube, the very thing this setting exists to change, so
    /// that is an error, and the recorder logs a stream size of 0.
    /// </summary>
    private void CreateStream()
    {
        int asked = settings.EffectiveStreamWidth;
        if (asked <= 0) return;
        int width = Mathf.Max(MinStreamWidth, asked & ~1);
        if (streamMaterial == null)
        {
            Shader shader = Shader.Find(StreamShaderName);
            if (shader == null)
            {
                Debug.LogError($"Sphere360Display: shader '{StreamShaderName}' not found, so the sphere shows the " +
                               $"{CubeEdge}-pixel cube, not a {width}x{width / 2} live stream (a player build needs " +
                               "it in Always Included Shaders).", this);
                return;
            }
            streamMaterial = new Material(shader) { name = "Sphere360Stream" };
        }
        stream = new RenderTexture(width, width / 2, 0)
        {
            name = "Sphere360Stream",
            useMipMap = true,
            autoGenerateMips = true,
            filterMode = FilterMode.Trilinear,
            anisoLevel = 4,
            wrapModeU = TextureWrapMode.Repeat,
            wrapModeV = TextureWrapMode.Clamp,
        };
        if (!stream.Create() || !stream.IsCreated())
        {
            Debug.LogError($"Sphere360Display: the {width}x{width / 2} live stream could not be created, so the " +
                           $"sphere shows the {CubeEdge}-pixel cube.", this);
            Destroy(stream);
            stream = null;
            return;
        }
        // Black until the first complete cube, rather than whatever the memory held.
        RenderTexture previous = RenderTexture.active;
        RenderTexture.active = stream;
        GL.Clear(false, true, Color.black);
        RenderTexture.active = previous;
    }

    // The prefab leaves every FPV camera enabled with no target texture, so with no ScreenSpawn to drive them they
    // would redraw the city every frame for nobody. Only the Camera component goes: FPVCameraScript keeps moving the
    // FPV transform, which WalkerPatrol's sleep test and PyUniSharingFast's lone-drone recentre still read.
    private void DisableFeedCameras(List<GameObject> swarm)
    {
        foreach (GameObject d in swarm)
        {
            Transform fpv = d != null ? d.transform.Find("FPV") : null;
            Camera c = fpv != null ? fpv.GetComponent<Camera>() : null;
            if (c == null || !c.enabled) continue;
            c.enabled = false;
            disabledFpvCameras.Add(c);
        }
    }

    /// <summary>
    /// Puts the rig in the arena, as ScreenSpawn.SpawnScreens does, and takes over what is behind the sphere:
    /// CockpitRoom off (the sphere covers it), the Arena box hidden and the eye cameras cleared to black, mirroring
    /// CockpitRoom.Engage. The sphere writes no depth, so either the skybox or the box would otherwise draw over it.
    /// </summary>
    private void TakeOverBackdrop()
    {
        GameObject player = GameObject.FindGameObjectWithTag("Player");
        rig = player != null ? player.GetComponent<OVRCameraRig>() : null;
        if (rig == null) rig = FindObjectOfType<OVRCameraRig>();
        arena = GameObject.FindGameObjectWithTag("Arena");
        if (rig == null) Debug.LogWarning("Sphere360Display: no OVRCameraRig in the scene.", this);
        if (arena == null) Debug.LogWarning("Sphere360Display: no GameObject tagged 'Arena' in the scene.", this);
        if (rig != null && arena != null) rig.transform.position = arena.transform.position;

        cockpitRoom = FindObjectOfType<CockpitRoom>();
        if (cockpitRoom != null && cockpitRoom.enabled) cockpitRoom.enabled = false;
        else cockpitRoom = null;

        if (arena != null)
        {
            foreach (Renderer r in arena.GetComponentsInChildren<Renderer>())
            {
                if (!r.enabled) continue;
                r.enabled = false;
                hiddenArenaRenderers.Add(r);
            }
        }
        if (rig != null)
        {
            foreach (Camera c in rig.GetComponentsInChildren<Camera>(true))
            {
                clearedCameras.Add((c, c.clearFlags, c.backgroundColor));
                c.clearFlags = CameraClearFlags.SolidColor;
                c.backgroundColor = Color.black;
            }
        }
    }

    private void CreateSphere()
    {
        Shader shader = Shader.Find(ShaderName);
        if (shader == null)
        {
            Debug.LogError($"Sphere360Display: shader '{ShaderName}' not found (a player build needs it in Always " +
                           "Included Shaders).", this);
            return;
        }
        material = new Material(shader) { name = "Sphere360View" };
        BindTextures();

        sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        sphere.name = "Sphere360";
        Collider c = sphere.GetComponent<Collider>();
        if (c != null) Destroy(c);

        // On the feed screens' layer, the only one the eye cameras draw.
        ScreenSpawn screens = GetComponent<ScreenSpawn>();
        string layerName = screens != null ? screens.screenLayerName : "UI";
        int layer = LayerMask.NameToLayer(layerName);
        if (layer >= 0) sphere.layer = layer;
        else Debug.LogWarning($"Sphere360Display: layer '{layerName}' does not exist; the eye cameras may not draw " +
                              "the sphere.", this);

        // The lookup is by direction, so the radius only has to sit inside the eye cameras' clip planes.
        float radius = MaxSphereRadius;
        if (rig != null)
        {
            foreach (Camera eye in rig.GetComponentsInChildren<Camera>(true))
            {
                radius = Mathf.Min(radius, 0.5f * eye.farClipPlane);
            }
        }
        sphere.transform.localScale = Vector3.one * (2f * radius);   // the primitive's radius is 0.5

        MeshRenderer mr = sphere.GetComponent<MeshRenderer>();
        mr.sharedMaterial = material;
        mr.shadowCastingMode = ShadowCastingMode.Off;
        mr.receiveShadows = false;
        mr.lightProbeUsage = LightProbeUsage.Off;
        mr.reflectionProbeUsage = ReflectionProbeUsage.Off;
        mr.allowOcclusionWhenDynamic = false;
        PlaceSphere();
    }

    private void BindTextures()
    {
        if (material == null) return;
        material.SetTexture("_Cube", cube);
        material.SetTexture("_Stream", stream);
        if (stream != null) material.EnableKeyword("SPHERE_STREAM");
        else material.DisableKeyword("SPHERE_STREAM");
    }

    /// <summary>
    /// The preset switch. The key toggles MatchedToScreens115 and MatchedToFeeds; any change of
    /// <see cref="Settings.preset"/>, by the key or in the inspector, rebuilds the cube and the stream and draws a whole
    /// cube at once (one heavy frame), so the sphere never shows a half-built one.
    /// </summary>
    private void PollPreset()
    {
        if (settings.cyclePresetKey != KeyCode.None && Input.GetKeyDown(settings.cyclePresetKey))
        {
            // The key toggles the sphere matched to today's screens (scale 1.15) and MatchedToFeeds, which internal_4's
            // sphere runs flew (2026-11-27, the user's call; it stepped 10 -> 13 -> MatchedToFeeds -> CubeAsRendered
            // on 2026-11-26, and toggled CubeAsRendered and MatchedToFeeds before). Every other preset is reached only
            // through the inspector.
            Preset[] cycle = { Preset.MatchedToScreens115, Preset.MatchedToFeeds };
            int at = Array.IndexOf(cycle, settings.preset);
            settings.preset = cycle[(at + 1) % cycle.Length];
        }
        // Custom's own cube size and stream width rebuild too (2026-11-26), so a width can be tried in Play.
        var wanted = PresetValues(settings.preset, settings.cubeSize, settings.streamWidth);
        if (settings.preset == builtPreset && wanted == builtValues) return;

        builtPreset = settings.preset;
        builtValues = wanted;
        PresetSwitches++;
        secondHalfDue = false;
        ReleaseStream();
        ReleaseCube();
        if (!CreateCube()) return;   // logged; the display is off
        CreateStream();
        BindTextures();
        RenderFaces(AllFaces, position);
        Refreshes++;
        PublishStream();
        lastRefreshTime = Time.unscaledTime;
        Debug.Log($"Sphere360Display: now {Describe()}.", this);
        ShowLabel($"{builtPreset}\n{CubeEdge} cube, " +
                  (stream != null ? $"{StreamWidth}x{StreamHeight} stream" : "shown directly"));
    }

    /// <summary>
    /// The preset's name, 1.5 m in front of the pilot where they were looking at the switch, for a few seconds: in the
    /// headset there is no other way to tell which one is on. On the screens' layer, which only the eye cameras draw, so
    /// the cube never sees it.
    /// </summary>
    private void ShowLabel(string text)
    {
        Transform head = rig != null ? rig.centerEyeAnchor : null;
        if (head == null || sphere == null) return;
        if (label == null)
        {
            var go = new GameObject("Sphere360Label") { layer = sphere.layer };
            label = go.AddComponent<TMPro.TextMeshPro>();
            if (label.font == null)
            {
                Destroy(go);
                label = null;
                return;
            }
            label.alignment = TMPro.TextAlignmentOptions.Center;
            label.color = Color.white;
            label.outlineWidth = 0.2f;
            label.outlineColor = Color.black;
            label.enableAutoSizing = true;
            label.fontSizeMin = 0.1f;
            label.fontSizeMax = 100f;
            label.rectTransform.sizeDelta = new Vector2(0.9f, 0.22f);
            label.renderer.shadowCastingMode = ShadowCastingMode.Off;
            label.renderer.receiveShadows = false;
        }
        Vector3 forward = Vector3.ProjectOnPlane(head.forward, Vector3.up);
        if (forward.sqrMagnitude < 1e-4f) forward = Vector3.forward;
        forward.Normalize();
        // A TextMeshPro reads from its own -Z side, so its +Z points away from the pilot.
        label.transform.SetPositionAndRotation(head.position + 1.5f * forward, Quaternion.LookRotation(forward));
        label.text = text;
        label.gameObject.SetActive(true);
        labelHideTime = Time.unscaledTime + LabelSeconds;
    }

    private void ReleaseCube()
    {
        ReleaseFaceTargets();
        if (cube == null) return;
        if (material != null) material.SetTexture("_Cube", null);
        cube.Release();
        Destroy(cube);
        cube = null;
    }

    private void ReleaseStream()
    {
        if (stream == null) return;
        if (material != null) material.SetTexture("_Stream", null);
        stream.Release();
        Destroy(stream);
        stream = null;
    }

    /// <summary>
    /// Records the state the coming physics step starts from. Runs before VelocityControl's FixedUpdate (the execution
    /// order), so the heading setpoint is still the previous step's; together with the values read in LateUpdate this
    /// gives the last two physics states, as Rigidbody interpolation would.
    /// </summary>
    private void FixedUpdate()
    {
        if (!Active || body == null || velocity == null) return;
        previousPosition = body.position;
        previousHeadingDeg = velocity.HeadingSetpointRad * Mathf.Rad2Deg;
        havePrevious = true;
    }

    private void LateUpdate()
    {
        if (!Active) return;
        InterpolatePose();
        PollPreset();
        if (cube == null) return;
        StepRefresh();
        UpdateDisplayRotation();
        PlaceSphere();
        if (label != null && label.gameObject.activeSelf && Time.unscaledTime > labelHideTime)
        {
            label.gameObject.SetActive(false);
        }
    }

    // The body's position (DroneParent), not the FPV mount 0.4 m forward of it, which would swing the eye round on
    // every turn: the products' lenses sit on the body's axis.
    private void InterpolatePose()
    {
        Vector3 current = body.position;
        float currentHeading = velocity.HeadingSetpointRad * Mathf.Rad2Deg;
        if (!havePrevious)
        {
            position = current;
            headingDeg = currentHeading;
            return;
        }
        float a = Time.fixedDeltaTime > 0f ? Mathf.Clamp01((Time.time - Time.fixedTime) / Time.fixedDeltaTime) : 1f;
        position = Vector3.Lerp(previousPosition, current, a);
        headingDeg = Mathf.LerpAngle(previousHeadingDeg, currentHeading, a);
    }

    // Due once a refresh interval has passed, less half a frame, which locks to every second frame at 72 fps and to
    // every frame at 36. A dead drone's camera holds its last picture.
    private void StepRefresh()
    {
        smoothedFrameTime = Mathf.Lerp(smoothedFrameTime, Time.unscaledDeltaTime, 0.1f);
        if (secondHalfDue)
        {
            secondHalfDue = false;
            RenderFaces(SecondHalf, halfRenderPosition);
            Refreshes++;
            PublishStream();
            return;
        }
        if (velocity.State != null && !velocity.State.IsAlive) return;
        float interval = 1f / Mathf.Max(1f, settings.refreshHz);
        if (Time.unscaledTime - lastRefreshTime < interval - 0.5f * smoothedFrameTime) return;
        lastRefreshTime = Time.unscaledTime;

        if (settings.splitFaces)
        {
            // Both halves from one position, so the static city meets itself across the split; only what moved in
            // the frame between them can show it.
            halfRenderPosition = position;
            RenderFaces(FirstHalf, halfRenderPosition);
            secondHalfDue = true;
        }
        else
        {
            RenderFaces(AllFaces, position);
            Refreshes++;
            PublishStream();
        }
    }

    private void RenderFaces(int mask, Vector3 from)
    {
        cubeCamera.transform.position = from;
        bool ok;
        if (fpvScript != null) fpvScript.SetOwnBodyHidden(true);
        try
        {
            CityLighting lighting = CityLighting.Active;
            ok = lighting != null && lighting.isActiveAndEnabled
                ? RenderFacesLit(mask, lighting)
                : cubeCamera.RenderToCubemap(cube, mask);
        }
        finally
        {
            if (fpvScript != null) fpvScript.SetOwnBodyHidden(false);
        }
        if (!ok && !renderFailed)
        {
            renderFailed = true;
            Debug.LogError("Sphere360Display: RenderToCubemap failed; the sphere will not refresh.", this);
        }
        FPVCameraScript.CountRenders(FaceCount(mask));
        LastRenderPosition = from;
        HasRendered = true;
    }

    // Each face's view, as RenderToCubemap orients them (the D3D cube convention): +X, -X, +Y, -Y, +Z, -Z.
    private static readonly Quaternion[] FaceRotations =
    {
        Quaternion.LookRotation(Vector3.right, Vector3.up),
        Quaternion.LookRotation(Vector3.left, Vector3.up),
        Quaternion.LookRotation(Vector3.up, Vector3.back),
        Quaternion.LookRotation(Vector3.down, Vector3.forward),
        Quaternion.LookRotation(Vector3.forward, Vector3.up),
        Quaternion.LookRotation(Vector3.back, Vector3.up),
    };

    /// <summary>
    /// The faces in <paramref name="mask"/>, each rendered as a 90 deg square view into a 2D target that CityLighting
    /// shades (as it shades a feed: the same depth format, the same two full-screen draws) and copied into the cube.
    /// </summary>
    private bool RenderFacesLit(int mask, CityLighting lighting)
    {
        int size = cube.width;
        if (faceTarget == null || faceTarget.width != size)
        {
            ReleaseFaceTargets();
            var desc = new RenderTextureDescriptor(size, size, cube.graphicsFormat, CityLighting.FeedDepthFormat)
            {
                msaaSamples = 1,
                useMipMap = false,
            };
            faceTarget = new RenderTexture(desc) { name = "Sphere360Face" };
            desc.depthStencilFormat = UnityEngine.Experimental.Rendering.GraphicsFormat.None;
            faceFlipped = new RenderTexture(desc) { name = "Sphere360FaceFlipped" };
            if (!faceTarget.Create() || !faceFlipped.Create()) return false;
        }
        lighting.Include(cubeCamera);
        cubeCamera.targetTexture = faceTarget;
        cubeCamera.fieldOfView = 90f;
        cubeCamera.aspect = 1f;
        for (int face = 0; face < 6; face++)
        {
            if ((mask & (1 << face)) == 0) continue;
            cubeCamera.transform.rotation = FaceRotations[face];
            cubeCamera.Render();
            // A 2D target holds its rows the other way up from a cube face (measured: copied straight across, the
            // sphere showed the city upside down), so the face is turned over on the way in.
            Graphics.Blit(faceTarget, faceFlipped, new Vector2(1f, -1f), new Vector2(0f, 1f));
            Graphics.CopyTexture(faceFlipped, 0, 0, cube, face, 0);
        }
        cubeCamera.targetTexture = null;
        cubeCamera.transform.rotation = Quaternion.identity;
        return true;
    }

    private void ReleaseFaceTargets()
    {
        foreach (RenderTexture rt in new[] { faceTarget, faceFlipped })
        {
            if (rt == null) continue;
            rt.Release();
            Destroy(rt);
        }
        faceTarget = null;
        faceFlipped = null;
    }

    /// <summary>
    /// Sends a complete cube down the live link: its mips, then the resample into the stream's frame. Only whole
    /// cubes, as a product sends whole frames; under splitFaces the first half waits for the second.
    /// </summary>
    private void PublishStream()
    {
        if (stream == null || streamMaterial == null)
        {
            // Shown directly: the lit path's copies leave a mipmapped cube's mips to be made here.
            if (stream == null && cube.useMipMap && !cube.autoGenerateMips) cube.GenerateMips();
            return;
        }
        cube.GenerateMips();
        streamMaterial.SetTexture("_Cube", cube);
        streamMaterial.SetFloat("_CubeEdge", cube.width);
        streamMaterial.SetVector("_StreamSize",
            new Vector4(stream.width, stream.height, 1f / stream.width, 1f / stream.height));
        Graphics.Blit(null, stream, streamMaterial);
    }

    private static int FaceCount(int mask)
    {
        int n = 0;
        for (; mask != 0; mask &= mask - 1) n++;
        return n;
    }

    /// <summary>
    /// Sets the display->city rotation. B is the body yaw PyUniSharingFast has turned the rig to, in 50 Hz steps (its
    /// lone-drone lock follows the heading setpoint); h is that setpoint interpolated. Turning with the drone, the
    /// sphere sits at 90 + (B - h): world-fixed at the display's 90 deg whenever the two agree, and taking back the
    /// step in between, so the city turns smoothly in front of the pilot. World-fixed, it turns with the rig instead,
    /// at the offset latched at the start and at every recentre, so the city holds still in the room.
    /// </summary>
    private void UpdateDisplayRotation()
    {
        float turning = 90f + Mathf.DeltaAngle(headingDeg, PyUniSharingFast.BodyYawDegrees);
        float yaw = turning;
        if (settings.heading == HeadingMode.WorldFixed && rig != null)
        {
            float rigYaw = rig.transform.eulerAngles.y;
            if (latchedCalibration != PyUniSharingFast.CalibrationCount)
            {
                latchedCalibration = PyUniSharingFast.CalibrationCount;
                worldFixedOffset = Mathf.DeltaAngle(rigYaw, turning);
            }
            yaw = rigYaw + worldFixedOffset;
        }
        yaw = Mathf.Repeat(yaw, 360f);

        SphereYawDegrees = yaw;
        DisplayToCity = Quaternion.Euler(0f, -yaw, 0f);
        if (material != null)
        {
            material.SetMatrix("_DisplayToCity", Matrix4x4.Rotate(DisplayToCity));
            material.SetFloat("_BandHalfDeg", settings.bandHalfDeg);
            material.SetFloat("_BandCentreDeg", FPVCameraScript.SharedPitch);
        }
    }

    // Centred on the head, though at this radius and with a lookup by direction a frame's lag would not show.
    private void PlaceSphere()
    {
        if (sphere == null) return;
        Transform head = rig != null ? rig.centerEyeAnchor : null;
        if (head != null) sphere.transform.position = head.position;
        else if (rig != null) sphere.transform.position = rig.transform.position;
        else if (arena != null) sphere.transform.position = arena.transform.position;
        sphere.transform.rotation = Quaternion.identity;
    }

    private void OnDisable()
    {
        if (Instance == this)
        {
            Active = false;
            Instance = null;
        }
        if (sphere != null) sphere.SetActive(false);
        if (label != null) label.gameObject.SetActive(false);
        RestoreBackdrop();
    }

    private void OnDestroy()
    {
        RestoreBackdrop();
        if (sphere != null) Destroy(sphere);
        if (label != null) Destroy(label.gameObject);
        if (material != null) Destroy(material);
        if (streamMaterial != null) Destroy(streamMaterial);
        ReleaseStream();
        if (cubeCamera != null) Destroy(cubeCamera.gameObject);
        ReleaseCube();
    }

    private void RestoreBackdrop()
    {
        foreach (Renderer r in hiddenArenaRenderers)
        {
            if (r != null) r.enabled = true;
        }
        hiddenArenaRenderers.Clear();
        foreach (var cleared in clearedCameras)
        {
            if (cleared.camera == null) continue;
            cleared.camera.clearFlags = cleared.flags;
            cleared.camera.backgroundColor = cleared.background;
        }
        clearedCameras.Clear();
        foreach (Camera c in disabledFpvCameras)
        {
            if (c != null) c.enabled = true;
        }
        disabledFpvCameras.Clear();
        if (cockpitRoom != null)
        {
            cockpitRoom.enabled = true;
            cockpitRoom = null;
        }
    }
}
