//! Menu principal — écrans Root / Play / Options.
//!
//! Le menu est *piloté* par l'App : celle-ci route les inputs (clavier /
//! souris) vers `Menu::on_*` et récupère une `MenuAction` qui dicte la
//! transition (charger une map, quitter, résumer le jeu).
//!
//! Le dessin passe par le moteur vectoriel du HUD (`q3_renderer::text`) et
//! le vocabulaire commun de `crate::hud`. Les maps installées montrent leur
//! image d'aperçu (`levelshots/`), la Réunion une carte vectorielle.
//!
//! # Persistance
//!
//! Les options modifiées s'écrivent directement dans la `CvarRegistry` via
//! la méthode `set`. Comme ces cvars sont enregistrées avec le flag
//! `ARCHIVE`, elles sont automatiquement sauvegardées dans `q3config.cfg`
//! au prochain `exiting` (cf. `app::user_config_path`).

use q3_common::cvar::CvarRegistry;
use crate::hud::{self, rgb, AMBER, CYAN, GREEN, MUTED, ORANGE, RED, TEXT};
use q3_renderer::glyphs::Icon;
use q3_renderer::text::Panel;
use q3_renderer::Renderer;
use winit::keyboard::KeyCode;

/// Tronque `s` pour qu'il tienne dans `width`, avec « ... » s'il dépasse.
/// La coupe se fait entre caractères : les noms de fichiers accentués
/// n'ont pas des lettres d'un octet.
fn fit(r: &mut Renderer, s: &str, scale: f32, width: f32) -> String {
    if r.ui().label_width(scale, s) <= width {
        return s.to_string();
    }
    let mut cut: String = s.to_string();
    while cut.pop().is_some() {
        let short = format!("{}...", cut.trim_end());
        if r.ui().label_width(scale, &short) <= width {
            return short;
        }
    }
    String::new()
}

/// Commande dessinée à droite d'une ligne.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Control {
    /// Simple texte (ou rien).
    Text,
    /// Curseur sur une cvar : `(nom, défaut, min, max, pas)`.
    Slider(&'static str, f32, f32, f32, f32),
    /// Interrupteur.
    Toggle(bool),
    /// Choix parmi plusieurs, entre deux flèches.
    Choice,
    /// Ouvre une sous-page.
    Opens,
}

/// Pages du menu. `Root` est l'entrée, `Play` liste les maps, `Options`
/// expose les cvars ajustables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuPage {
    Root,
    Play,
    Options,
    /// Sous-page « réglages gameplay » — sensibilité, FOV, invert pitch.
    Gameplay,
    /// Sous-page « affichage » — résolution, fullscreen, vsync, bloom.
    Video,
    /// Sous-page « audio » — master, musique, SFX.
    Audio,
    /// Sous-page « lecteur audio » — liste des fichiers music du
    /// dossier utilisateur + bouton stop.
    Music,
    /// **Map downloader** (v0.9.5++) — liste des maps community du
    /// catalogue + statut de téléchargement.  Click → lance DL.
    MapDownloader,
    /// **Battle Royale Réunion** — lieu de largage, nombre de bots,
    /// lancement du match ou exploration libre de l'île.
    BattleRoyale,
}

/// Lieux de largage proposés : libellé affiché, clé passée à la commande
/// `br` (cf. `app::place_key`).
pub const BR_ZONES: &[(&str, &str)] = &[
    ("WHOLE ISLAND", "island"),
    ("RANDOM PLACE", "random"),
    ("L'HERMITAGE", "hermitage"),
    ("SAINT-GILLES", "saintgilles"),
    ("BOUCAN CANOT", "boucan"),
    ("SAINT-DENIS", "saintdenis"),
    ("SAINT-PIERRE", "saintpierre"),
    ("LE PORT", "leport"),
    ("MAFATE", "mafate"),
    ("CILAOS", "cilaos"),
    ("LA FOURNAISE", "fournaise"),
    ("PITON DES NEIGES", "neiges"),
    ("MAIDO", "maido"),
];

/// Action retournée par le menu à l'App. `None` = aucun effet ; l'App
/// continue à router les inputs au menu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MenuAction {
    None,
    /// Le joueur ferme le menu — l'App doit rendre la main au gameplay.
    /// Émis sur `RESUME` et sur `Escape` quand le menu est sur Root et
    /// qu'une partie est en cours.
    Resume,
    /// Charger la map dont le chemin VFS est donné (ex `maps/q3dm1.bsp`).
    LoadMap(String),
    /// Demande de quitter l'application.
    Quit,
    /// Applique la résolution `(width, height)` à la fenêtre via winit.
    /// L'App appelle `Window::request_inner_size`. Sur fullscreen
    /// borderless, la taille est ignorée par l'OS mais on garde la
    /// trace pour les retours en mode fenêtré.
    ApplyResolution { width: u32, height: u32 },
    /// Bascule entre fenêtré et fullscreen borderless.
    ToggleFullscreen,
    /// Active / désactive vsync. Demande recréation de la swapchain.
    ToggleVsync,
    /// **Music player** (v0.9.5+) — joue le fichier audio donné en
    /// loop comme musique de fond.  Path absolu.
    PlayMusicFile(std::path::PathBuf),
    /// Stoppe la musique de fond.
    StopMusic,
    /// **Map downloader** (v0.9.5++) — lance le DL d'une map du
    /// catalogue par son `id`.  Le moteur utilise `MapDownloader::start`.
    DownloadMap(String),
    /// **Editor mode** (v0.9.6) — bascule le mode éditeur de props
    /// GLB.  L'App ferme le menu et active `editor_enabled`.
    ToggleEditor,
    /// **Battle Royale Réunion** — charge l'île ; `Some(lieu)` lance un
    /// match en zone sur ce lieu, `None` l'exploration libre.
    StartBattleRoyale(Option<String>),
    /// Joue le trailer en plein écran, avec le son.
    PlayTrailer,
}

/// Rectangle cliquable en pixels écran — utilisé à la fois pour le dessin
/// et la détection de clic/hover.
#[derive(Debug, Clone, Copy)]
struct ItemRect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl ItemRect {
    fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

/// Résolutions proposées dans la sous-page Vidéo. Cycle via flèches
/// gauche/droite.  Couvre les ratios 16:9 / 16:10 standard, le 21:9
/// ultra-wide (UW), le 32:9 super-ultra-wide (SUW) et la 4K.
///
/// Le moteur applique automatiquement un scaling **Hor+** sur l'aspect
/// (cf. `Camera::set_horizontal_fov_4_3`) — passer en 32:9 élargit le
/// champ visuel horizontalement sans rogner verticalement, ce qui est
/// le comportement attendu par les joueurs sur écrans ultra-larges.
pub const RESOLUTIONS: &[(u32, u32, &str)] = &[
    // ─── 16:9 / 16:10 standard ───
    (1280,  720, "1280×720 HD 16:9"),
    (1600,  900, "1600×900 16:9"),
    (1920, 1080, "1920×1080 FHD 16:9"),
    (1920, 1200, "1920×1200 16:10"),
    (2560, 1440, "2560×1440 QHD 16:9"),
    (3840, 2160, "3840×2160 4K 16:9"),
    // ─── 21:9 ultra-wide ───
    (2560, 1080, "2560×1080 UW 21:9"),
    (3440, 1440, "3440×1440 UWQHD 21:9"),
    (3840, 1600, "3840×1600 UW+ 21:9"),
    (5120, 2160, "5120×2160 5K2K 21:9"),
    // ─── 32:9 super-ultra-wide ───
    (3840, 1080, "3840×1080 SUW 32:9"),
    (5120, 1440, "5120×1440 DQHD 32:9"),
    (7680, 2160, "7680×2160 Dual4K 32:9"),
];

/// État du menu. Mutable — stocké dans `App`.
pub struct Menu {
    /// Le menu est-il affiché et reçoit-il les inputs ?
    pub open: bool,
    /// Page courante.
    pub page: MenuPage,
    /// Index de l'item sélectionné au clavier (flèches haut/bas + Entrée).
    pub selected: usize,
    /// Dernière position souris (coin haut-gauche = (0,0), en pixels).
    /// Utilisée pour colorer l'item survolé et pour décider du clic.
    pub mouse: (f32, f32),
    /// Liste des maps trouvées dans le VFS (cachée au boot pour ne pas
    /// re-scanner à chaque frame).
    pub map_list: Vec<String>,
    /// Offset de défilement pour `Play` quand la liste dépasse l'écran.
    pub play_scroll: usize,
    /// Une partie est-elle en cours ? Active l'item `RESUME` sur Root.
    pub in_game: bool,
    /// Index courant dans `RESOLUTIONS` — affiché dans la page Vidéo,
    /// avancé via flèches G/D, appliqué via Entrée.
    pub resolution_idx: usize,
    /// État courant fullscreen (affiché ON/OFF dans la page Vidéo).
    pub fullscreen: bool,
    /// Vsync activée (affichée ON/OFF, toggleable).
    pub vsync: bool,
    /// **Music player** (v0.9.5+) — liste des fichiers audio détectés
    /// (rafraîchie à l'entrée de la sous-page Music).  Chaque entrée
    /// est un path absolu cliquable pour lancer la lecture.
    pub music_tracks: Vec<std::path::PathBuf>,
    /// Path de la track en cours de lecture, `None` = silence.
    /// Affiché en haut de la page Music pour feedback visuel.
    pub music_now_playing: Option<std::path::PathBuf>,
    /// Offset de scroll pour la page Music quand >N tracks.
    pub music_scroll: usize,
    /// **Map downloader** (v0.9.5++) — catalogue résolu au boot,
    /// `(id, label)` chacun cliquable pour lancer le DL.
    pub mapdl_catalog: Vec<(String, String)>,
    /// Status courant du job de DL (texte court à afficher en haut
    /// de la page MapDownloader).  Vide si idle.
    pub mapdl_status: String,
    /// Lieu de largage choisi (index dans [`BR_ZONES`]).
    pub br_zone_idx: usize,
    /// Un fond vidéo est affiché derrière le menu : le voile reste
    /// translucide au lieu d'un aplat opaque.
    pub backdrop: bool,
    /// Horloge du menu (secondes) — anime la sélection.
    pub time: f32,
    /// Écran de chargement : titre affiché à la place du menu pendant
    /// qu'une carte se charge.
    pub loading: Option<&'static str>,
    /// Curseur tenu à la souris (index de l'item).
    drag: Option<usize>,
    /// Noms complets des arènes (`q3dm1` → `Arena Gate`).
    pub titles: std::collections::HashMap<String, String>,
    /// Map dont l'aperçu est demandé, et s'il est disponible.
    pub preview: (String, bool),
    /// Littoral de la Réunion (unités monde), pour la carte de largage.
    coast: Vec<(f32, f32)>,
    places: Vec<q3_terrain::Poi>,
}

impl Menu {
    /// Nombre d'items max visibles en même temps sur la page `Play`.
    const PLAY_VISIBLE: usize = 14;

    pub fn new(map_list: Vec<String>, in_game: bool) -> Self {
        Self {
            open: false,
            page: MenuPage::Root,
            selected: 0,
            mouse: (0.0, 0.0),
            map_list,
            play_scroll: 0,
            in_game,
            resolution_idx: 2, // 1920×1080 par défaut
            fullscreen: false,
            vsync: true,
            music_tracks: Vec::new(),
            music_now_playing: None,
            music_scroll: 0,
            mapdl_catalog: Vec::new(),
            mapdl_status: String::new(),
            br_zone_idx: 0,
            backdrop: false,
            time: 0.0,
            loading: None,
            drag: None,
            titles: Default::default(),
            preview: Default::default(),
            coast: q3_terrain::synth::reunion_coast(160),
            places: q3_terrain::poi::reunion_pois(),
        }
    }

    /// Nom court (sans dossier ni extension) de la map sélectionnée sur
    /// la page ARENA : c'est l'aperçu à charger.
    pub fn wanted_preview(&self) -> Option<String> {
        (self.open && self.page == MenuPage::Play && self.selected > 0)
            .then(|| self.map_list.get(self.selected - 1))
            .flatten()
            .map(|m| Self::short_name(m).to_string())
    }

    fn short_name(path: &str) -> &str {
        let p = path.strip_prefix("maps/").unwrap_or(path);
        p.strip_suffix(".bsp").unwrap_or(p)
    }

    /// Charge le catalogue map downloader dans le menu.  Appelé par
    /// l'App au boot (et après un éventuel reload futur).
    pub fn set_mapdl_catalog(&mut self, entries: Vec<(String, String)>) {
        self.mapdl_catalog = entries;
    }

    /// Met à jour la ligne de statut du downloader.
    pub fn set_mapdl_status(&mut self, status: String) {
        self.mapdl_status = status;
    }

    /// Recharge la liste des fichiers music affichés dans la sous-page.
    pub fn set_music_tracks(&mut self, tracks: Vec<std::path::PathBuf>) {
        self.music_tracks = tracks;
        self.music_scroll = 0;
        // clamp selected si on en avait sélectionné un.
        let n = self.item_count();
        if self.selected >= n {
            self.selected = n.saturating_sub(1);
        }
    }

    pub fn set_music_now_playing(&mut self, p: Option<std::path::PathBuf>) {
        self.music_now_playing = p;
    }

    /// Synchronise l'état "résolution courante" du menu avec la taille
    /// fenêtre réelle (utile au boot ou après un resize externe).  Si
    /// la taille ne matche aucun preset, on prend le plus proche.
    pub fn set_window_size(&mut self, width: u32, height: u32) {
        let mut best = (0usize, u32::MAX);
        for (i, &(w, h, _)) in RESOLUTIONS.iter().enumerate() {
            let dw = w.abs_diff(width);
            let dh = h.abs_diff(height);
            let score = dw + dh;
            if score < best.1 {
                best = (i, score);
            }
        }
        self.resolution_idx = best.0;
    }

    /// Synchronise l'état fullscreen du menu (appelé après que l'App
    /// applique le toggle pour que l'UI affiche l'état réel).
    pub fn set_fullscreen(&mut self, fs: bool) {
        self.fullscreen = fs;
    }

    /// Met à jour la liste des maps (ex. après un téléchargement de map
    /// qui a remonté le VFS à chaud).
    pub fn set_map_list(&mut self, list: Vec<String>) {
        self.map_list = list;
        if self.page == MenuPage::Play {
            self.selected = 0;
            self.play_scroll = 0;
        }
    }

    /// À appeler quand le joueur entre ou sort du gameplay. Affecte la
    /// présence de l'item `RESUME`.
    pub fn set_in_game(&mut self, in_game: bool) {
        self.in_game = in_game;
        // Si on était sur `Root` et l'item RESUME apparaît/disparaît,
        // l'index sélectionné peut déborder — on le reclampe.
        self.clamp_selected();
    }

    /// Ouvre le menu sur `Root`. Reset le scroll et la sélection.
    pub fn open_root(&mut self) {
        self.open = true;
        self.page = MenuPage::Root;
        self.selected = 0;
        self.play_scroll = 0;
    }

    /// Ferme le menu sans action side-effect — juste l'état local.
    pub fn close(&mut self) {
        self.open = false;
    }

    /// Change de page et reset la sélection/scroll.
    fn go(&mut self, page: MenuPage) {
        self.page = page;
        self.selected = 0;
        self.play_scroll = 0;
    }

    fn clamp_selected(&mut self) {
        let count = self.item_count();
        if count == 0 {
            self.selected = 0;
        } else if self.selected >= count {
            self.selected = count - 1;
        }
    }

    /// Nombre d'items interactifs de la page courante.
    fn item_count(&self) -> usize {
        match self.page {
            MenuPage::Root => {
                // ARENA, BATTLE ROYALE, TRAILER, OPTIONS, QUIT
                // (+ RESUME si in_game).
                5 + if self.in_game { 1 } else { 0 }
            }
            MenuPage::Play => 1 + self.map_list.len(),
            MenuPage::Options => {
                // BACK + 4 sous-pages (Gameplay/Video/Audio/MapDownloader)
                // + EDITOR MODE (v0.9.6).
                6
            }
            MenuPage::Gameplay => {
                // BACK + sensitivity + FOV + invert pitch + mouse smoothing.
                5
            }
            MenuPage::Video => {
                // BACK + résolution + fullscreen + vsync + bloom + apply.
                6
            }
            MenuPage::Audio => {
                // BACK + master + SFX + music + button MUSIC PLAYER.
                5
            }
            MenuPage::Music => {
                // BACK + STOP + N tracks visibles (cap 12). Si la
                // liste est vide, on garde juste 2 items interactifs
                // (les 2 lignes "no music" sont des labels indicatifs
                // — on les ajoute aux labels mais elles ne comptent
                // pas dans item_count pour ne pas pouvoir les sélectionner).
                if self.music_tracks.is_empty() {
                    2
                } else {
                    2 + self.music_tracks.len().min(12)
                }
            }
            MenuPage::MapDownloader => {
                // BACK + N entrées catalogue (cap 12 visibles).
                1 + self.mapdl_catalog.len().min(12)
            }
            // BACK + lieu + bots + START + FREE ROAM.
            MenuPage::BattleRoyale => 5,
        }
    }

    // ============================================================
    //   Input
    // ============================================================

    /// Gère une touche clavier. Retourne l'action résultante.
    pub fn on_key(&mut self, key: KeyCode, cvars: &CvarRegistry) -> MenuAction {
        match key {
            KeyCode::Escape => {
                if self.page == MenuPage::Root {
                    if self.in_game {
                        self.open = false;
                        return MenuAction::Resume;
                    } else {
                        return MenuAction::Quit;
                    }
                } else {
                    self.go(MenuPage::Root);
                }
            }
            KeyCode::ArrowUp | KeyCode::KeyW => {
                if self.selected == 0 {
                    self.selected = self.item_count().saturating_sub(1);
                } else {
                    self.selected -= 1;
                }
                self.ensure_scroll_in_view();
            }
            KeyCode::ArrowDown | KeyCode::KeyS => {
                let n = self.item_count();
                if n > 0 {
                    self.selected = (self.selected + 1) % n;
                }
                self.ensure_scroll_in_view();
            }
            KeyCode::Enter | KeyCode::NumpadEnter | KeyCode::Space => {
                return self.activate_selected(cvars);
            }
            KeyCode::ArrowLeft => match self.page {
                MenuPage::Gameplay | MenuPage::Video | MenuPage::Audio | MenuPage::BattleRoyale => {
                    self.adjust_option(self.selected, -1, cvars);
                }
                _ => {}
            },
            KeyCode::ArrowRight => match self.page {
                MenuPage::Gameplay | MenuPage::Video | MenuPage::Audio | MenuPage::BattleRoyale => {
                    self.adjust_option(self.selected, 1, cvars);
                }
                _ => {}
            },
            _ => {}
        }
        MenuAction::None
    }

    /// Met à jour la position souris. Le clamp de `selected` suit l'hover
    /// pour que le clavier enchaîne depuis l'item sous le curseur.
    pub fn on_mouse_move(&mut self, x: f32, y: f32, fb_w: f32, fb_h: f32, cvars: &CvarRegistry) {
        self.mouse = (x, y);
        if let Some(index) = self.drag {
            self.slide_to(index, x, fb_w, fb_h, cvars);
            return;
        }
        // Recalcule les rects et cherche celui qui contient la souris.
        let rects = self.layout(fb_w, fb_h);
        for (i, r) in rects.iter().enumerate() {
            if r.contains(x, y) {
                self.selected = i;
                break;
            }
        }
    }

    /// Clic gauche — active l'item sous le curseur s'il y en a un.
    pub fn on_mouse_click(
        &mut self,
        x: f32,
        y: f32,
        fb_w: f32,
        fb_h: f32,
        cvars: &CvarRegistry,
    ) -> MenuAction {
        let rects = self.layout(fb_w, fb_h);
        for (i, r) in rects.iter().enumerate() {
            if r.contains(x, y) {
                self.selected = i;
                let (left, width) = Self::control_span(r, Self::ui_scale(fb_h));
                match self.control(i, cvars) {
                    Control::Slider(..) if x >= left - 12.0 => {
                        self.drag = Some(i);
                        self.slide_to(i, x, fb_w, fb_h, cvars);
                        return MenuAction::None;
                    }
                    // Flèche de gauche : valeur précédente ; ailleurs : suivante.
                    Control::Choice => {
                        let dir = if x >= left && x < left + width * 0.3 { -1 } else { 1 };
                        self.adjust_option(i, dir, cvars);
                        return MenuAction::None;
                    }
                    _ => {}
                }
                return self.activate_selected(cvars);
            }
        }
        MenuAction::None
    }

    /// Bouton relâché : le curseur tenu est lâché.
    pub fn on_mouse_release(&mut self) {
        self.drag = None;
    }

    /// Règle le curseur `index` d'après la position `x` de la souris.
    fn slide_to(&mut self, index: usize, x: f32, fb_w: f32, fb_h: f32, cvars: &CvarRegistry) {
        let Control::Slider(name, _, min, max, step) = self.control(index, cvars) else { return };
        let Some(rect) = self.layout(fb_w, fb_h).get(index).copied() else { return };
        let (left, width) = Self::track(&rect, Self::ui_scale(fb_h));
        let t = ((x - left) / width).clamp(0.0, 1.0);
        let value = (((min + (max - min) * t) / step).round() * step).clamp(min, max);
        let _ = cvars.set(name, &if step >= 1.0 { format!("{value:.0}") } else { format!("{value:.2}") });
    }

    /// Zone de la commande dans une ligne : `(x, largeur)`.
    fn control_span(rect: &ItemRect, ui: f32) -> (f32, f32) {
        let w = rect.w * 0.50;
        (rect.x + rect.w - w - 20.0 * ui, w)
    }

    /// Rail d'un curseur (la valeur s'écrit à sa droite).
    fn track(rect: &ItemRect, ui: f32) -> (f32, f32) {
        let (x, w) = Self::control_span(rect, ui);
        (x, w - 84.0 * ui)
    }

    /// Commande de la ligne `index` sur la page courante.
    fn control(&self, index: usize, cvars: &CvarRegistry) -> Control {
        match (self.page, index) {
            (MenuPage::Gameplay, 1) => Control::Slider("sensitivity", 5.0, 0.5, 30.0, 0.5),
            (MenuPage::Gameplay, 2) => Control::Slider("cg_fov", 90.0, 60.0, 130.0, 1.0),
            (MenuPage::Gameplay, 3) => Control::Toggle(cvars.get_f32("m_pitch").unwrap_or(0.022) < 0.0),
            (MenuPage::Gameplay, 4) => Control::Slider("m_smoothing", 0.0, 0.0, 0.9, 0.05),
            (MenuPage::Video, 1) => Control::Choice,
            (MenuPage::Video, 2) => Control::Toggle(self.fullscreen),
            (MenuPage::Video, 3) => Control::Toggle(self.vsync),
            (MenuPage::Video, 4) => Control::Toggle(cvars.get_i32("r_bloom").unwrap_or(1) != 0),
            (MenuPage::Audio, 1) => Control::Slider("s_volume", 0.8, 0.0, 1.0, 0.05),
            (MenuPage::Audio, 2) => Control::Slider("s_sfxvolume", 1.0, 0.0, 1.0, 0.05),
            (MenuPage::Audio, 3) => Control::Slider("s_musicvolume", 0.25, 0.0, 1.0, 0.05),
            (MenuPage::Audio, 4) | (MenuPage::Options, 1..=5) => Control::Opens,
            (MenuPage::BattleRoyale, 1) => Control::Choice,
            (MenuPage::BattleRoyale, 2) => {
                let (name, default) = self.br_bots_cvar();
                Control::Slider(name, default as f32, 1.0, 99.0, 1.0)
            }
            _ => Control::Text,
        }
    }

    /// Icône de la ligne `index`.
    fn icon(&self, index: usize) -> Option<Icon> {
        let root = index + usize::from(!self.in_game);
        Some(match (self.page, index) {
            (MenuPage::Root, _) => match root {
                0 => Icon::Play,
                1 => Icon::Crosshair,
                2 => Icon::Mountain,
                3 => Icon::Monitor,
                4 => Icon::Gear,
                _ => Icon::Exit,
            },
            (_, 0) => Icon::Back,
            (MenuPage::Options, 1) => Icon::Mouse,
            (MenuPage::Options, 2) => Icon::Monitor,
            (MenuPage::Options, 3) => Icon::Speaker,
            (MenuPage::Options | MenuPage::MapDownloader, _) if self.page == MenuPage::MapDownloader || index == 4 => Icon::Download,
            (MenuPage::Options, _) => Icon::Wrench,
            (MenuPage::Audio, 4) | (MenuPage::Music, _) => Icon::Note,
            (MenuPage::BattleRoyale, 1) => Icon::Diamond,
            (MenuPage::BattleRoyale, 2) => Icon::People,
            (MenuPage::BattleRoyale, 3) | (MenuPage::Video, 5) => Icon::Play,
            (MenuPage::BattleRoyale, _) => Icon::Mountain,
            _ => return None,
        })
    }

    /// Molette — sur la page `Play`, défile la liste.
    pub fn on_scroll(&mut self, lines: f32) {
        if self.page != MenuPage::Play {
            return;
        }
        let delta = lines.round() as isize;
        if delta > 0 {
            self.play_scroll = self.play_scroll.saturating_sub(delta as usize);
        } else if delta < 0 {
            let max = self
                .map_list
                .len()
                .saturating_sub(Self::PLAY_VISIBLE);
            self.play_scroll = (self.play_scroll + (-delta) as usize).min(max);
        }
    }

    fn ensure_scroll_in_view(&mut self) {
        if self.page != MenuPage::Play {
            return;
        }
        // Index dans la liste maps (selected 0 = BACK, 1..N+1 = maps).
        if self.selected == 0 {
            self.play_scroll = 0;
            return;
        }
        let map_idx = self.selected - 1;
        if map_idx < self.play_scroll {
            self.play_scroll = map_idx;
        } else if map_idx >= self.play_scroll + Self::PLAY_VISIBLE {
            self.play_scroll = map_idx + 1 - Self::PLAY_VISIBLE;
        }
    }

    fn activate_selected(&mut self, cvars: &CvarRegistry) -> MenuAction {
        match self.page {
            MenuPage::Root => {
                let offset: usize = if self.in_game { 0 } else { 1 };
                let logical = self.selected + offset;
                match logical {
                    0 => return MenuAction::Resume,
                    1 => self.go(MenuPage::Play),
                    2 => self.go(MenuPage::BattleRoyale),
                    3 => return MenuAction::PlayTrailer,
                    4 => self.go(MenuPage::Options),
                    5 => return MenuAction::Quit,
                    _ => {}
                }
            }
            MenuPage::Play => {
                if self.selected == 0 {
                    self.go(MenuPage::Root);
                } else {
                    let idx = self.selected - 1;
                    if let Some(map) = self.map_list.get(idx).cloned() {
                        self.open = false;
                        return MenuAction::LoadMap(map);
                    }
                }
            }
            MenuPage::Options => match self.selected {
                0 => self.go(MenuPage::Root),
                1 => self.go(MenuPage::Gameplay),
                2 => self.go(MenuPage::Video),
                3 => self.go(MenuPage::Audio),
                4 => self.go(MenuPage::MapDownloader),
                5 => return MenuAction::ToggleEditor,
                _ => {}
            },
            MenuPage::Gameplay => {
                if self.selected == 0 {
                    self.go(MenuPage::Options);
                } else if self.selected == 3 {
                    // Toggle invert pitch — flip signe m_pitch.
                    let cur = cvars.get_f32("m_pitch").unwrap_or(0.022);
                    let _ = cvars.set("m_pitch", &format!("{:.3}", -cur));
                }
            }
            MenuPage::Video => match self.selected {
                0 => self.go(MenuPage::Options),
                2 => return MenuAction::ToggleFullscreen,
                3 => return MenuAction::ToggleVsync,
                4 => {
                    // Toggle bloom via cvar.
                    let cur = cvars.get_i32("r_bloom").unwrap_or(1);
                    let _ = cvars.set("r_bloom", &format!("{}", 1 - cur));
                }
                5 => {
                    // APPLY → applique la résolution courante.
                    let (w, h, _) = RESOLUTIONS[self.resolution_idx];
                    return MenuAction::ApplyResolution { width: w, height: h };
                }
                _ => {}
            },
            MenuPage::Audio => match self.selected {
                0 => self.go(MenuPage::Options),
                4 => self.go(MenuPage::Music),
                _ => {}
            },
            MenuPage::Music => {
                if self.selected == 0 {
                    self.go(MenuPage::Audio);
                } else if self.selected == 1 {
                    return MenuAction::StopMusic;
                } else {
                    let idx = self.selected - 2 + self.music_scroll;
                    if let Some(path) = self.music_tracks.get(idx).cloned() {
                        return MenuAction::PlayMusicFile(path);
                    }
                }
            }
            MenuPage::MapDownloader => {
                if self.selected == 0 {
                    self.go(MenuPage::Options);
                } else {
                    let idx = self.selected - 1;
                    if let Some((id, _label)) = self.mapdl_catalog.get(idx).cloned() {
                        return MenuAction::DownloadMap(id);
                    }
                }
            }
            MenuPage::BattleRoyale => match self.selected {
                0 => self.go(MenuPage::Root),
                1 | 2 => self.adjust_option(self.selected, 1, cvars),
                3 => {
                    self.open = false;
                    let key = BR_ZONES[self.br_zone_idx.min(BR_ZONES.len() - 1)].1;
                    return MenuAction::StartBattleRoyale(Some(key.to_string()));
                }
                4 => {
                    self.open = false;
                    return MenuAction::StartBattleRoyale(None);
                }
                _ => {}
            },
        }
        MenuAction::None
    }

    fn adjust_option(&mut self, index: usize, dir: i32, cvars: &CvarRegistry) {
        let d = dir as f32;
        match self.page {
            MenuPage::Gameplay => match index {
                1 => {
                    let cur = cvars.get_f32("sensitivity").unwrap_or(5.0);
                    let new = (cur + 0.5 * d).clamp(0.5, 30.0);
                    let _ = cvars.set("sensitivity", &format!("{new:.2}"));
                }
                2 => {
                    let cur = cvars.get_f32("cg_fov").unwrap_or(90.0);
                    let new = (cur + 1.0 * d).clamp(60.0, 130.0);
                    let _ = cvars.set("cg_fov", &format!("{new:.0}"));
                }
                3 => {
                    let cur = cvars.get_f32("m_pitch").unwrap_or(0.022);
                    let _ = cvars.set("m_pitch", &format!("{:.3}", -cur));
                }
                4 => {
                    // mouse smoothing : 0..1, pas 0.05. 0 = pas de smoothing.
                    let cur = cvars.get_f32("m_smoothing").unwrap_or(0.0);
                    let new = (cur + 0.05 * d).clamp(0.0, 0.9);
                    let _ = cvars.set("m_smoothing", &format!("{new:.2}"));
                }
                _ => {}
            },
            MenuPage::Video => if index == 1 {
                // Cycle résolution.
                let n = RESOLUTIONS.len();
                let cur = self.resolution_idx as i32;
                let next = (cur + dir).rem_euclid(n as i32) as usize;
                self.resolution_idx = next;
            }, // les autres toggles/apply passent par activate_selected
            MenuPage::Audio => match index {
                1 => {
                    let cur = cvars.get_f32("s_volume").unwrap_or(0.8);
                    let new = (cur + 0.05 * d).clamp(0.0, 1.0);
                    let _ = cvars.set("s_volume", &format!("{new:.2}"));
                }
                2 => {
                    let cur = cvars.get_f32("s_sfxvolume").unwrap_or(1.0);
                    let new = (cur + 0.05 * d).clamp(0.0, 1.0);
                    let _ = cvars.set("s_sfxvolume", &format!("{new:.2}"));
                }
                3 => {
                    let cur = cvars.get_f32("s_musicvolume").unwrap_or(0.25);
                    let new = (cur + 0.05 * d).clamp(0.0, 1.0);
                    let _ = cvars.set("s_musicvolume", &format!("{new:.2}"));
                }
                _ => {}
            },
            MenuPage::BattleRoyale => match index {
                1 => {
                    let n = BR_ZONES.len() as i32;
                    self.br_zone_idx = (self.br_zone_idx as i32 + dir).rem_euclid(n) as usize;
                }
                2 => {
                    let (name, default) = self.br_bots_cvar();
                    let cur = cvars.get_i32(name).unwrap_or(default);
                    let new = (cur + dir).clamp(1, 99);
                    let _ = cvars.set(name, &format!("{new}"));
                }
                _ => {}
            },
            _ => {}
        }
    }

    // ============================================================
    //   Layout + Draw
    // ============================================================

    /// Cvar du nombre de bots pour le lieu choisi, et sa valeur par
    /// défaut : l'île entière a son propre réglage (bien plus de monde).
    fn br_bots_cvar(&self) -> (&'static str, i32) {
        if BR_ZONES[self.br_zone_idx.min(BR_ZONES.len() - 1)].1 == "island" {
            ("br_island_crowd", 98)
        } else {
            ("br_zone_bots", 11)
        }
    }

    /// Échelle de l'interface : 1.0 sur un écran de 1080 lignes.
    fn ui_scale(fb_h: f32) -> f32 {
        (fb_h / 1080.0).clamp(0.7, 2.0)
    }

    /// Cadre utile, centré (les écrans très larges gardent des marges) :
    /// `(x gauche, largeur, largeur de la colonne d'items)`.
    fn frame(fb_w: f32, fb_h: f32) -> (f32, f32, f32) {
        let ui = Self::ui_scale(fb_h);
        let w = (fb_w * 0.92).min(1760.0 * ui);
        let col = (680.0 * ui).min(w);
        ((fb_w - w) * 0.5, w, col)
    }

    /// Page à lignes serrées (listes de cartes, de musiques…) ?
    fn is_list_page(&self) -> bool {
        matches!(self.page, MenuPage::Play | MenuPage::Music | MenuPage::MapDownloader)
    }

    /// Calcule les rectangles cliquables des items de la page courante.
    /// L'ordre du `Vec` correspond à `selected` — `rects[self.selected]`
    /// est toujours l'item actif clavier.
    fn layout(&self, fb_w: f32, fb_h: f32) -> Vec<ItemRect> {
        let ui = Self::ui_scale(fb_h);
        let (x, _, w) = Self::frame(fb_w, fb_h);
        let list = self.is_list_page();
        let h = match self.page {
            _ if list => 35.0 * ui,
            MenuPage::Root => 62.0 * ui,
            _ => 54.0 * ui,
        };
        let gap = if list { 3.0 } else { 9.0 * ui };
        let mut y = fb_h * 0.30;
        let mut out = Vec::with_capacity(self.item_count());
        if self.page == MenuPage::Play {
            // BACK, puis la fenêtre visible de la liste ; les cartes hors
            // fenêtre gardent un rectangle vide pour que l'index reste
            // aligné sur `selected`.
            out.push(ItemRect { x, y, w, h });
            y += h + 10.0 * ui;
            for i in 0..self.map_list.len() {
                if i >= self.play_scroll && i < self.play_scroll + Self::PLAY_VISIBLE {
                    out.push(ItemRect { x, y, w, h });
                    y += h + gap;
                } else {
                    out.push(ItemRect { x: -1000.0, y: -1000.0, w: 0.0, h: 0.0 });
                }
            }
            return out;
        }
        for i in 0..self.item_count() {
            out.push(ItemRect { x, y, w, h });
            y += h + gap;
            // (Un peu d'air après BACK.)
            if i == 0 && self.page != MenuPage::Root {
                y += 10.0 * ui;
            }
        }
        out
    }

    /// Coupe `text` en lignes acceptées par `fits`, sur les espaces.
    fn wrap(text: &str, fits: impl Fn(&str) -> bool) -> Vec<String> {
        let mut lines: Vec<String> = Vec::new();
        for word in text.split_whitespace() {
            match lines.last_mut() {
                Some(line) if fits(&format!("{line} {word}")) => {
                    line.push(' ');
                    line.push_str(word);
                }
                _ => lines.push(word.to_string()),
            }
        }
        lines
    }

    /// Titre de la page (fil d'Ariane et grand titre).
    fn page_title(&self) -> &'static str {
        match self.page {
            MenuPage::Root => "MAIN MENU",
            MenuPage::Play => "ARENA",
            MenuPage::Options => "OPTIONS",
            MenuPage::Gameplay => "GAMEPLAY",
            MenuPage::Video => "VIDEO",
            MenuPage::Audio => "AUDIO",
            MenuPage::Music => "MUSIC PLAYER",
            MenuPage::MapDownloader => "MAP DOWNLOADER",
            MenuPage::BattleRoyale => "BATTLE ROYALE",
        }
    }

    /// Texte d'aide de l'item sélectionné (panneau de droite).
    fn describe(&self) -> &'static str {
        let root = self.selected + usize::from(!self.in_game);
        match (self.page, self.selected) {
            (MenuPage::Root, _) => match root {
                0 => "Back to the fight.",
                1 => "Classic arena deathmatch against bots. Pick any installed map.",
                2 => "Reunion Island at real scale. Drop from the plane, loot the camps, \
                      drive buggies and boats, and be the last one standing as the ring closes.",
                3 => "Watch the Rust Arena trailer.",
                4 => "Controls, display, sound and map downloads.",
                _ => "Leave the game. Settings are saved.",
            },
            (MenuPage::BattleRoyale, 1) => "WHOLE ISLAND: the ring starts around all of Reunion and closes in over \
                                            fifteen minutes. Or pick one place for a short match in a small zone.",
            (MenuPage::BattleRoyale, 2) => "Number of bots dropped with you. Up to 99.",
            (MenuPage::BattleRoyale, 3) => "Board the plane. SPACE to jump, SPACE again to fire the jetpack, \
                                            E to open crates and drive, M for the zone map.",
            (MenuPage::BattleRoyale, 4) => "Explore the whole island alone: no bots, no ring. \
                                            M opens the map, buggies and boats are waiting.",
            (MenuPage::Play, 0) | (MenuPage::Options, 0) | (MenuPage::BattleRoyale, 0) => "Return to the main menu.",
            (MenuPage::Play, _) => "Load this arena.",
            (MenuPage::Options, 1) => "Mouse sensitivity, field of view, pitch inversion.",
            (MenuPage::Options, 2) => "Resolution, fullscreen, vsync, bloom.",
            (MenuPage::Options, 3) => "Volumes and the music player.",
            (MenuPage::Options, 4) => "Download community maps. They appear under ARENA.",
            (MenuPage::Options, 5) => "Place and move props in the current map.",
            (MenuPage::Gameplay, 1) => "How fast the view turns with the mouse.",
            (MenuPage::Gameplay, 2) => "Horizontal field of view, in degrees.",
            (MenuPage::Gameplay, 3) => "Push the mouse forward to look down.",
            (MenuPage::Gameplay, 4) => "Smooths mouse movement. 0 is raw input.",
            (MenuPage::Video, 1) => "Pick a size with LEFT and RIGHT, then APPLY.",
            (MenuPage::Video, 2) => "Borderless fullscreen.",
            (MenuPage::Video, 3) => "Syncs frames to the display. Takes effect after a restart.",
            (MenuPage::Video, 4) => "Glow around bright lights.",
            (MenuPage::Video, 5) => "Resize the window to the chosen resolution.",
            (MenuPage::Audio, 1) => "Overall volume.",
            (MenuPage::Audio, 2) => "Weapons, impacts, footsteps.",
            (MenuPage::Audio, 3) => "Background music.",
            (MenuPage::Audio, 4) => "Play your own .ogg, .wav or .mp3 files.",
            (MenuPage::Music, 1) => "Silence the background music.",
            (MenuPage::Music, _) => "Play this track in a loop.",
            (MenuPage::MapDownloader, _) => "Download and install this map.",
            _ => "Go back.",
        }
    }

    /// Lieu de la Réunion désigné par une clé de [`BR_ZONES`].
    fn place(&self, key: &str) -> Option<&q3_terrain::Poi> {
        let name = match key {
            "hermitage" => "L'Hermitage",
            "saintgilles" => "Saint-Gilles-les-Bains",
            "boucan" => "Boucan Canot",
            "saintdenis" => "Saint-Denis",
            "saintpierre" => "Saint-Pierre",
            "leport" => "Le Port",
            "mafate" => "Mafate",
            "cilaos" => "Cilaos",
            "fournaise" => "Piton de la Fournaise",
            "neiges" => "Piton des Neiges",
            "maido" => "Maïdo",
            _ => return None,
        };
        self.places.iter().find(|p| p.name == name)
    }

    /// Carte vectorielle de l'île, avec la zone de largage choisie.
    fn draw_island(&self, r: &mut Renderer, x: f32, y: f32, w: f32, h: f32, ui: f32) {
        let reach = self.coast.iter().fold((1.0_f32, 1.0_f32), |m, p| (m.0.max(p.0.abs()), m.1.max(p.1.abs())));
        let k = (w / (reach.0 * 2.0)).min(h / (reach.1 * 2.0)) * 0.94;
        let at = |p: (f32, f32)| [x + w * 0.5 + p.0 * k, y + h * 0.5 - p.1 * k];
        let n = self.coast.len();
        let scaled = |p: (f32, f32), s: f32| (p.0 * s, p.1 * s);
        // Relief : couronnes de plus en plus claires vers les sommets.
        let bands = [(1.0, rgb(0x1E5A48, 0.95)), (0.74, rgb(0x2C7455, 0.95)), (0.46, rgb(0x5C8F5E, 0.95)), (0.20, rgb(0x9DAE7C, 0.95))];
        for i in 0..n {
            let (a, b) = (self.coast[i], self.coast[(i + 1) % n]);
            for (j, (outer, low)) in bands.iter().enumerate() {
                let (inner, high) = bands.get(j + 1).copied().unwrap_or((0.0, rgb(0xC9C7A0, 0.95)));
                r.ui().push_quad([at(scaled(a, inner)), at(scaled(b, inner)), at(scaled(b, *outer)), at(scaled(a, *outer))], [high, high, *low, *low]);
            }
        }
        for i in 0..n {
            r.ui().push_line(at(self.coast[i]), at(self.coast[(i + 1) % n]), 2.4 * ui, rgb(0xBFE6FF, 0.85));
        }
        for p in self.places.iter().filter(|p| p.tier >= 3) {
            let c = at((p.x, p.y));
            r.ui().push_icon(Icon::Diamond, c[0], c[1], 9.0 * ui, 0.0, rgb(0xFFFFFF, 0.45));
        }
        // Anneau sur la zone choisie (toute l'île par défaut).
        let key = BR_ZONES[self.br_zone_idx.min(BR_ZONES.len() - 1)].1;
        let beat = 0.5 + 0.5 * (self.time * 3.0).sin();
        let ring = |r: &mut Renderer, c: [f32; 2], radius: f32| {
            r.ui().push_arc(c[0], c[1], radius, 3.0 * ui, 0.0, std::f32::consts::TAU, hud::fade(ORANGE, 0.75 + 0.25 * beat));
            r.ui().push_arc(c[0], c[1], radius + (5.0 + 6.0 * beat) * ui, 1.5 * ui, 0.0, std::f32::consts::TAU, hud::fade(AMBER, 0.4));
        };
        match self.place(key) {
            Some(p) => {
                let c = at((p.x, p.y));
                ring(r, c, 20.0 * ui);
                r.ui().push_icon(Icon::Diamond, c[0], c[1], 15.0 * ui, 0.0, AMBER);
            }
            None if key == "island" => ring(r, [x + w * 0.5, y + h * 0.5], h * 0.47),
            None => hud::centered(r, x + w * 0.5, y + h * 0.5 - 40.0 * ui, 10.0 * ui, AMBER, 0.14, "?"),
        }
    }

    /// Dessine le menu. L'App l'appelle *après* le reste du HUD pour
    /// qu'il soit au premier plan.
    ///
    /// Colonne d'items à gauche d'un cadre centré, panneau d'aide (image
    /// de l'arène, carte de l'île ou texte) à droite, fil d'Ariane en haut,
    /// touches en bas. Avec un fond vidéo (`backdrop`), le voile reste
    /// translucide et s'épaissit côté texte.
    pub fn draw(&self, r: &mut Renderer, cvars: &CvarRegistry, fb_w: f32, fb_h: f32) {
        if !self.open {
            return;
        }
        let ui = Self::ui_scale(fb_h);
        let (x0, frame_w, col_w) = Self::frame(fb_w, fb_h);
        let ink = |a: f32| rgb(0x070B12, a);

        // ─────────── Écran de chargement ───────────
        if let Some(title) = self.loading {
            r.push_rect(0.0, 0.0, fb_w, fb_h, ink(if self.backdrop { 0.90 } else { 1.0 }));
            let cx = fb_w * 0.5;
            let y = fb_h * 0.44;
            r.ui().push_arc(cx, y - 96.0 * ui, 46.0 * ui, 5.0 * ui, 0.0, std::f32::consts::TAU, rgb(0x8FB4DC, 0.18));
            let turn = self.time * 3.0;
            r.ui().push_arc(cx, y - 96.0 * ui, 46.0 * ui, 5.0 * ui, turn, turn + 1.9, ORANGE);
            r.ui().push_icon(Icon::Mountain, cx, y - 96.0 * ui, 42.0 * ui, 0.0, AMBER);
            hud::centered(r, cx, y, 6.5 * ui, TEXT, 0.14, title);
            hud::centered(r, cx, y + 70.0 * ui, 2.0 * ui, MUTED, 0.0, "BUILDING TERRAIN, FOREST AND ROADS");
            return;
        }

        // ─────────── Panneau de droite : place et contenu ───────────
        let gap = 56.0 * ui;
        let panel_x = x0 + col_w + gap;
        let panel_w = (frame_w - col_w - gap).min(700.0 * ui);
        let panel_y = fb_h * 0.30;
        let has_panel = panel_w > 260.0 * ui;
        let pad = 24.0 * ui;
        let island = self.page == MenuPage::BattleRoyale
            || (self.page == MenuPage::Root && self.selected + usize::from(!self.in_game) == 2)
            || (self.page == MenuPage::Play && self.preview.0 == "br_reunion");
        let shot = has_panel && self.page == MenuPage::Play && self.preview.1 && self.wanted_preview().as_deref() == Some(&*self.preview.0);
        let media_w = panel_w - pad * 2.0;
        let media_h = if shot { (media_w * 0.75).min(fb_h * 0.42) } else { fb_h * 0.33 };

        // ─────────── Voile ───────────
        // (En partie : voile léger, le jeu reste visible derrière la pause.)
        let veil = if self.backdrop { 0.30 } else if self.in_game { 0.68 } else { 1.0 };
        if shot {
            // L'image passe sous le HUD : c'est elle qui porte le voile.
            let w = media_h / 0.75;
            r.show_map_image(panel_x + (panel_w - w) * 0.5, panel_y + pad, w, media_h, veil);
        } else {
            r.push_rect(0.0, 0.0, fb_w, fb_h, ink(veil));
            if veil >= 1.0 {
                // Sans vidéo : fond en dégradé plutôt qu'un aplat.
                let (top, low) = (rgb(0x16202E, 1.0), rgb(0x05070B, 1.0));
                r.ui().push_quad([[0.0, 0.0], [fb_w, 0.0], [fb_w, fb_h], [0.0, fb_h]], [top, rgb(0x2B1D14, 1.0), low, low]);
            }
        }
        let fade_w = panel_x - gap * 0.3;
        r.ui().push_quad([[0.0, 0.0], [fade_w, 0.0], [fade_w, fb_h], [0.0, fb_h]], [ink(0.82), ink(0.0), ink(0.0), ink(0.82)]);

        // ─────────── Barres haut et bas ───────────
        let bar_h = 64.0 * ui;
        let (dark, clear) = (rgb(0x000000, 0.85), rgb(0x000000, 0.0));
        for (y, h, a, b) in [(0.0, bar_h * 1.5, dark, clear), (fb_h - bar_h * 1.5, bar_h * 1.5, clear, dark)] {
            r.ui().push_quad([[0.0, y], [fb_w, y], [fb_w, y + h], [0.0, y + h]], [a, a, b, b]);
        }
        let crumb = 2.3 * ui;
        let crumb_y = 22.0 * ui;
        let mut trail = vec!["Q3 RUST"];
        match self.page {
            MenuPage::Root => {}
            MenuPage::Gameplay | MenuPage::Video | MenuPage::Audio | MenuPage::MapDownloader => trail.extend(["OPTIONS", self.page_title()]),
            MenuPage::Music => trail.extend(["OPTIONS", "AUDIO", self.page_title()]),
            _ => trail.push(self.page_title()),
        }
        let mut cx = x0;
        for (i, part) in trail.iter().enumerate() {
            if i > 0 {
                r.ui().push_icon(Icon::ChevronRight, cx + 9.0 * ui, crumb_y + 9.0 * ui, 13.0 * ui, 0.0, MUTED);
                cx += 24.0 * ui;
            }
            r.ui().push_label(cx, crumb_y, crumb, if i == 0 { ORANGE } else { TEXT }, 0.05, part);
            cx += r.ui().label_width(crumb, part) + 6.0 * ui;
        }
        hud::right_aligned(r, x0 + frame_w, crumb_y, 1.9 * ui, MUTED, 0.0, "V0.11");

        // ─────────── Titre / logo ───────────
        if self.page == MenuPage::Root {
            crate::logo::draw(r, x0, fb_h * 0.125, 1.05 * ui);
        } else {
            let ty = fb_h * 0.165;
            r.ui().push_label(x0, ty, 9.0 * ui, TEXT, 0.14, self.page_title());
            r.ui().push_panel(x0, ty + 84.0 * ui, 110.0 * ui, 5.0 * ui, &Panel::flat(2.5 * ui, ORANGE));
        }

        // ─────────── Items ───────────
        let rects = self.layout(fb_w, fb_h);
        let entries = self.entries(cvars);
        let scale = match self.page {
            _ if self.is_list_page() => 2.2 * ui,
            MenuPage::Root => 3.5 * ui,
            _ => 2.7 * ui,
        };
        for (i, (rect, (label, value))) in rects.iter().zip(entries.iter()).enumerate() {
            if rect.w > 0.0 {
                self.draw_item(r, i, rect, (label, value), scale, ui, cvars);
            }
        }
        // Liste défilante : ascenseur et position.
        if self.page == MenuPage::Play && self.map_list.len() > Self::PLAY_VISIBLE {
            let count = self.map_list.len() as f32;
            let first = rects[1 + self.play_scroll];
            let last = rects[(self.play_scroll + Self::PLAY_VISIBLE).min(self.map_list.len())];
            let (sx, h) = (x0 + col_w + 12.0 * ui, last.y + last.h - first.y);
            r.ui().push_panel(sx, first.y, 6.0 * ui, h, &Panel::flat(3.0 * ui, rgb(0x8FB4DC, 0.16)));
            let thumb = h * Self::PLAY_VISIBLE as f32 / count;
            r.ui().push_panel(sx, first.y + h * self.play_scroll as f32 / count, 6.0 * ui, thumb, &Panel::flat(3.0 * ui, ORANGE));
        }

        // ─────────── Panneau d'aide ───────────
        if has_panel {
            let text_scale = 2.15 * ui;
            let heading = entries.get(self.selected).map(|e| e.0.clone()).unwrap_or_default();
            let (heading, sub) = match entries.get(self.selected) {
                Some((short, title)) if self.page == MenuPage::Play && !title.is_empty() => (title.to_uppercase(), short.to_uppercase()),
                _ => (heading, String::new()),
            };
            let heading = fit(r, &heading, 4.0 * ui, media_w);
            let lines = {
                let text = r.ui();
                let room = if shot || island { media_w } else { media_w - 110.0 * ui };
                Self::wrap(self.describe(), |l| text.label_width(text_scale, l) <= room)
            };
            let media = if shot || island { media_h + 18.0 * ui } else { 0.0 };
            let chips = if island && self.page != MenuPage::Play { 58.0 * ui } else { 0.0 };
            let line_h = 27.0 * ui;
            let body = 62.0 * ui + lines.len() as f32 * line_h;
            let panel_h = pad * 2.0 + media + body + chips;
            let tint = if shot { 0.0 } else { 1.0 };
            r.ui().push_panel(
                panel_x,
                panel_y,
                panel_w,
                panel_h,
                &Panel {
                    radius: 20.0 * ui,
                    bevel: true,
                    top: rgb(0x1C2838, 0.94 * tint),
                    bottom: rgb(0x0A0F17, 0.95 * tint),
                    border: rgb(0x8FB4DC, 0.30),
                    border_width: 1.5 * ui,
                },
            );
            let tx = panel_x + pad;
            if shot {
                // (Le fond du texte, sous l'image et non par-dessus.)
                r.ui().push_panel(tx - 8.0 * ui, panel_y + pad + media_h + 8.0 * ui, media_w + 16.0 * ui, body + 8.0 * ui, &Panel::flat(10.0 * ui, rgb(0x0A0F17, 0.80)));
            } else if island {
                self.draw_island(r, tx, panel_y + pad, media_w, media_h, ui);
            } else if let Some(icon) = self.icon(self.selected) {
                r.ui().push_icon(icon, panel_x + panel_w - 74.0 * ui, panel_y + 74.0 * ui, 92.0 * ui, 0.0, rgb(0x8FB4DC, 0.16));
            }
            let y = panel_y + pad + media;
            r.ui().push_label(tx, y, 4.0 * ui, TEXT, 0.12, &heading);
            if !sub.is_empty() {
                hud::right_aligned(r, tx + media_w, y + 12.0 * ui, 2.0 * ui, MUTED, 0.0, &sub);
            }
            r.ui().push_panel(tx, y + 42.0 * ui, 56.0 * ui, 3.0 * ui, &Panel::flat(1.5 * ui, ORANGE));
            for (k, line) in lines.iter().enumerate() {
                r.ui().push_label(tx, y + 62.0 * ui + k as f32 * line_h, text_scale, rgb(0xC6D0DE, 1.0), 0.0, line);
            }
            if chips > 0.0 {
                let (name, default) = self.br_bots_cvar();
                let bots = cvars.get_i32(name).unwrap_or(default);
                let zone = BR_ZONES[self.br_zone_idx.min(BR_ZONES.len() - 1)].0;
                let cy = y + body + 14.0 * ui;
                let mut cx = tx;
                for (icon, text) in [(Icon::Diamond, zone.to_string()), (Icon::People, format!("{} PLAYERS", bots + 1))] {
                    let w = r.ui().label_width(2.2 * ui, &text) + 52.0 * ui;
                    r.ui().push_panel(cx, cy, w, 38.0 * ui, &Panel { border: rgb(0xFF8A1F, 0.5), border_width: 1.2 * ui, ..Panel::flat(19.0 * ui, rgb(0x3A2410, 0.9)) });
                    r.ui().push_icon(icon, cx + 21.0 * ui, cy + 19.0 * ui, 20.0 * ui, 0.0, ORANGE);
                    r.ui().push_label(cx + 38.0 * ui, cy + 10.0 * ui, 2.2 * ui, AMBER, 0.05, &text);
                    cx += w + 12.0 * ui;
                }
            }
        }

        // ─────────── Map downloader : ligne de statut ───────────
        if self.page == MenuPage::MapDownloader && !self.mapdl_status.is_empty() {
            let lc = self.mapdl_status.to_ascii_lowercase();
            let color = if lc.contains("erreur") || lc.contains("inconnu") {
                RED
            } else if lc.contains("installee") || lc.contains("dispo") {
                GREEN
            } else {
                CYAN
            };
            let text = fit(r, &self.mapdl_status, 2.1 * ui, frame_w * 0.9);
            hud::notice(r, x0, fb_h - bar_h - 48.0 * ui, 2.1 * ui, color, &text, 1.0);
        }

        // ─────────── Rappel des touches ───────────
        let hints: &[(&str, &str)] = match self.page {
            MenuPage::Root | MenuPage::Options => &[("UP/DOWN", "SELECT"), ("ENTER", "OPEN"), ("ESC", "BACK")],
            MenuPage::Play => &[("UP/DOWN", "SELECT"), ("ENTER", "LOAD"), ("WHEEL", "SCROLL"), ("ESC", "BACK")],
            MenuPage::Music => &[("UP/DOWN", "SELECT"), ("ENTER", "PLAY"), ("ESC", "BACK")],
            MenuPage::MapDownloader => &[("UP/DOWN", "SELECT"), ("ENTER", "DOWNLOAD"), ("ESC", "BACK")],
            _ => &[("UP/DOWN", "SELECT"), ("LEFT/RIGHT", "CHANGE"), ("ENTER", "CONFIRM"), ("ESC", "BACK")],
        };
        let hint = 1.9 * ui;
        let hy = fb_h - 42.0 * ui;
        let mut hx = x0;
        for (key, what) in hints {
            hx += hud::key_cap(r, hx, hy, hint, key) + 10.0 * ui;
            r.ui().push_label(hx, hy + 2.5 * hint, hint, MUTED, 0.0, what);
            hx += r.ui().label_width(hint, what) + 28.0 * ui;
        }
    }

    /// Une ligne du menu : fond, icône, libellé et commande.
    #[allow(clippy::too_many_arguments)]
    fn draw_item(&self, r: &mut Renderer, i: usize, rect: &ItemRect, (label, value): (&str, &str), scale: f32, ui: f32, cvars: &CvarRegistry) {
        let on = i == self.selected;
        // (La sélection respire lentement.)
        let pulse = 0.75 + 0.25 * (self.time * 4.0).sin();
        let radius = (rect.h * 0.24).min(14.0 * ui);
        if on {
            r.ui().push_glow(rect.x, rect.y, rect.w, rect.h, radius, 20.0 * ui, hud::fade(ORANGE, 0.28 * pulse));
        }
        let (top, bottom, border) = if on {
            (rgb(0xB9560F, 0.94), rgb(0x6E2E07, 0.94), rgb(0xFFC27A, 0.9))
        } else {
            (rgb(0x1B2635, 0.90), rgb(0x0C121B, 0.92), rgb(0x8FB4DC, 0.18))
        };
        r.ui().push_panel(rect.x, rect.y, rect.w, rect.h, &Panel { radius, bevel: true, top, bottom, border, border_width: 1.3 * ui });
        let cy = rect.y + rect.h * 0.5;
        let mut x = rect.x + 22.0 * ui;
        if let Some(icon) = self.icon(i) {
            let size = (rect.h * 0.52).min(32.0 * ui);
            r.ui().push_icon(icon, x + size * 0.5, cy, size, 0.0, if on { rgb(0xFFE7BF, 1.0) } else { ORANGE });
            x += size + 16.0 * ui;
        }
        let control = self.control(i, cvars);
        let right = rect.x + rect.w - 20.0 * ui;
        let ty = cy - 4.0 * scale;
        let (cx, cw) = Self::control_span(rect, ui);
        let room = match control {
            Control::Text if value.is_empty() => right - x,
            Control::Opens => right - 40.0 * ui - x,
            _ => cx - 14.0 * ui - x,
        };
        let text = fit(r, label, scale, room);
        r.ui().push_label(x, ty, scale, if on { rgb(0xFFFFFF, 1.0) } else { rgb(0xD3DCE8, 1.0) }, 0.08, &text);
        let tint = if on { rgb(0xFFE7BF, 1.0) } else { CYAN };
        match control {
            Control::Text => {
                if !value.is_empty() {
                    let text = fit(r, value, scale * 0.86, cw);
                    hud::right_aligned(r, right, cy - 4.0 * scale * 0.86, scale * 0.86, if on { tint } else { MUTED }, 0.0, &text);
                }
            }
            Control::Opens => r.ui().push_icon(Icon::ChevronRight, right - 8.0 * ui, cy, 20.0 * ui, 0.0, tint),
            Control::Choice => {
                for (icon, at) in [(Icon::ChevronLeft, cx + 9.0 * ui), (Icon::ChevronRight, right - 9.0 * ui)] {
                    r.ui().push_icon(icon, at, cy, 20.0 * ui, 0.0, tint);
                }
                let text = fit(r, value, scale * 0.9, cw - 48.0 * ui);
                hud::centered(r, cx + cw * 0.5, cy - 4.0 * scale * 0.9, scale * 0.9, TEXT, 0.05, &text);
            }
            Control::Toggle(state) => {
                let (w, h) = (58.0 * ui, 28.0 * ui);
                let (x, y) = (right - w, cy - h * 0.5);
                let fill = if state { rgb(0x2FA862, 1.0) } else { rgb(0x10161F, 0.95) };
                r.ui().push_panel(x, y, w, h, &Panel { border: rgb(0xFFFFFF, 0.35), border_width: 1.2 * ui, ..Panel::flat(h * 0.5, fill) });
                let knob = h - 8.0 * ui;
                let kx = if state { x + w - knob - 4.0 * ui } else { x + 4.0 * ui };
                r.ui().push_panel(kx, y + 4.0 * ui, knob, knob, &Panel::flat(knob * 0.5, if state { TEXT } else { MUTED }));
                hud::right_aligned(r, x - 14.0 * ui, ty, scale, if state { TEXT } else { MUTED }, 0.05, value);
            }
            Control::Slider(name, default, min, max, _) => {
                let t = ((cvars.get_f32(name).unwrap_or(default) - min) / (max - min)).clamp(0.0, 1.0);
                let (x, w) = Self::track(rect, ui);
                let h = 8.0 * ui;
                r.ui().push_panel(x, cy - h * 0.5, w, h, &Panel::flat(h * 0.5, rgb(0x05080D, 0.9)));
                r.ui().push_panel(x, cy - h * 0.5, (w * t).max(h), h, &Panel::flat(h * 0.5, if on { AMBER } else { CYAN }));
                let knob = 20.0 * ui;
                r.ui().push_glow(x + w * t - knob * 0.5, cy - knob * 0.5, knob, knob, knob * 0.5, 6.0 * ui, rgb(0x000000, 0.5));
                r.ui().push_panel(x + w * t - knob * 0.5, cy - knob * 0.5, knob, knob, &Panel::flat(knob * 0.5, TEXT));
                hud::right_aligned(r, right, ty, scale, TEXT, 0.05, value);
            }
        }
    }

    /// Items de la page courante, dans le même ordre que `layout` :
    /// libellé et valeur (alignée à droite ; vide s'il n'y en a pas).
    fn entries(&self, cvars: &CvarRegistry) -> Vec<(String, String)> {
        let item = |label: &str, value: String| (label.to_string(), value);
        let plain = |label: &str| (label.to_string(), String::new());
        let on_off = |b: bool| if b { "ON".to_string() } else { "OFF".to_string() };
        match self.page {
            MenuPage::Root => {
                let mut v = Vec::with_capacity(6);
                if self.in_game {
                    v.push(plain("RESUME"));
                }
                v.push(plain("ARENA"));
                v.push(plain("BATTLE ROYALE"));
                v.push(plain("TRAILER"));
                v.push(plain("OPTIONS"));
                v.push(plain("QUIT"));
                v
            }
            MenuPage::Play => {
                let mut v = Vec::with_capacity(self.map_list.len() + 1);
                v.push(plain("BACK"));
                for m in &self.map_list {
                    // Nom court, et nom complet de l'arène s'il est connu.
                    let short = Self::short_name(m);
                    let title = self.titles.get(&short.to_ascii_lowercase()).cloned().unwrap_or_default();
                    v.push(item(short, title));
                }
                v
            }
            MenuPage::Options => vec![
                plain("BACK"),
                item("GAMEPLAY", String::new()),
                item("VIDEO", String::new()),
                item("AUDIO", String::new()),
                item("MAP DOWNLOADER", String::new()),
                item("EDITOR MODE", String::new()),
            ],
            MenuPage::Gameplay => {
                let sens = cvars.get_f32("sensitivity").unwrap_or(5.0);
                let fov = cvars.get_f32("cg_fov").unwrap_or(90.0);
                let inv = cvars.get_f32("m_pitch").unwrap_or(0.022) < 0.0;
                let smooth = cvars.get_f32("m_smoothing").unwrap_or(0.0);
                vec![
                    plain("BACK"),
                    item("SENSITIVITY", format!("{sens:.1}")),
                    item("FIELD OF VIEW", format!("{fov:.0}")),
                    item("INVERT PITCH", on_off(inv)),
                    item("MOUSE SMOOTHING", format!("{smooth:.2}")),
                ]
            }
            MenuPage::Video => {
                // (`×` n'existe pas dans la police : remplacé par `x`.)
                let res = RESOLUTIONS[self.resolution_idx].2.replace('×', "x");
                let bloom = cvars.get_i32("r_bloom").unwrap_or(1) != 0;
                vec![
                    plain("BACK"),
                    item("RESOLUTION", res),
                    item("FULLSCREEN", on_off(self.fullscreen)),
                    item("VSYNC", on_off(self.vsync)),
                    item("BLOOM", on_off(bloom)),
                    plain("APPLY RESOLUTION"),
                ]
            }
            MenuPage::Audio => {
                let pct = |name: &str, default: f32| {
                    format!("{:.0}%", cvars.get_f32(name).unwrap_or(default) * 100.0)
                };
                vec![
                    plain("BACK"),
                    item("MASTER VOLUME", pct("s_volume", 0.8)),
                    item("SFX VOLUME", pct("s_sfxvolume", 1.0)),
                    item("MUSIC VOLUME", pct("s_musicvolume", 0.25)),
                    item("MUSIC PLAYER", String::new()),
                ]
            }
            MenuPage::Music => {
                let mut v = Vec::with_capacity(2 + self.music_tracks.len().min(12));
                v.push(plain("BACK"));
                let playing = self.music_now_playing.is_some();
                v.push(item("STOP MUSIC", if playing { String::new() } else { "SILENT".into() }));
                let cap = self.music_tracks.len().min(12);
                let scroll_end = (self.music_scroll + cap).min(self.music_tracks.len());
                for p in &self.music_tracks[self.music_scroll.min(scroll_end)..scroll_end] {
                    let short = p.file_name().and_then(|s| s.to_str()).unwrap_or("?");
                    let now = self.music_now_playing.as_ref().is_some_and(|np| np == p);
                    v.push(item(short, if now { "PLAYING".into() } else { String::new() }));
                }
                if self.music_tracks.is_empty() {
                    v.push(plain("(no music files found)"));
                    v.push(plain("put .ogg/.wav in assets/music"));
                }
                v
            }
            MenuPage::MapDownloader => {
                let mut v = Vec::with_capacity(2 + self.mapdl_catalog.len().min(12));
                v.push(plain("BACK"));
                for (_, label) in self.mapdl_catalog.iter().take(12) {
                    v.push(plain(label));
                }
                if self.mapdl_catalog.is_empty() {
                    v.push(plain("(catalog empty)"));
                }
                v
            }
            MenuPage::BattleRoyale => {
                let zone = BR_ZONES[self.br_zone_idx.min(BR_ZONES.len() - 1)].0;
                let (name, default) = self.br_bots_cvar();
                let bots = cvars.get_i32(name).unwrap_or(default);
                vec![
                    plain("BACK"),
                    item("DROP ZONE", zone.into()),
                    item("BOTS", bots.to_string()),
                    plain("START MATCH"),
                    plain("FREE ROAM"),
                ]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(in_game: bool, maps: &[&str]) -> (Menu, CvarRegistry) {
        let cvars = CvarRegistry::new();
        use q3_common::cvar::CvarFlags;
        cvars.register("sensitivity", "5.0", CvarFlags::ARCHIVE);
        cvars.register("s_volume", "0.8", CvarFlags::ARCHIVE);
        cvars.register("m_pitch", "0.022", CvarFlags::ARCHIVE);
        cvars.register("cg_fov", "90", CvarFlags::ARCHIVE);
        let menu = Menu::new(maps.iter().map(|s| s.to_string()).collect(), in_game);
        (menu, cvars)
    }

    #[test]
    fn root_without_game_has_play_options_quit() {
        let (menu, cv) = fixture(false, &[]);
        assert_eq!(menu.item_count(), 5);
        assert_eq!(menu.entries(&cv).len(), 5);
    }

    #[test]
    fn root_with_game_includes_resume() {
        let (menu, cv) = fixture(true, &[]);
        assert_eq!(menu.item_count(), 6);
        assert_eq!(menu.entries(&cv)[0].0, "RESUME");
    }

    #[test]
    fn escape_on_root_without_game_quits() {
        let (mut menu, cv) = fixture(false, &[]);
        menu.open_root();
        assert_eq!(menu.on_key(KeyCode::Escape, &cv), MenuAction::Quit);
    }

    #[test]
    fn escape_on_root_with_game_resumes() {
        let (mut menu, cv) = fixture(true, &[]);
        menu.open_root();
        assert_eq!(menu.on_key(KeyCode::Escape, &cv), MenuAction::Resume);
        assert!(!menu.open);
    }

    #[test]
    fn play_navigation_loads_map() {
        let (mut menu, cv) = fixture(false, &["maps/q3dm1.bsp", "maps/q3dm6.bsp"]);
        menu.open_root();
        // Navigate to PLAY (first item without RESUME)
        assert_eq!(menu.on_key(KeyCode::Enter, &cv), MenuAction::None);
        assert_eq!(menu.page, MenuPage::Play);
        // ↓ passe BACK et tombe sur q3dm1
        menu.on_key(KeyCode::ArrowDown, &cv);
        assert_eq!(menu.selected, 1);
        let act = menu.on_key(KeyCode::Enter, &cv);
        assert_eq!(act, MenuAction::LoadMap("maps/q3dm1.bsp".into()));
        assert!(!menu.open, "charger une map referme le menu");
    }

    #[test]
    fn gameplay_left_right_adjust_sensitivity() {
        let (mut menu, cv) = fixture(false, &[]);
        // Sub-page Gameplay : index 1 = sensitivity.
        menu.page = MenuPage::Gameplay;
        menu.selected = 1;
        menu.on_key(KeyCode::ArrowRight, &cv);
        assert_eq!(cv.get_f32("sensitivity"), Some(5.5));
        menu.on_key(KeyCode::ArrowLeft, &cv);
        menu.on_key(KeyCode::ArrowLeft, &cv);
        assert_eq!(cv.get_f32("sensitivity"), Some(4.5));
    }

    #[test]
    fn gameplay_sensitivity_clamps() {
        let (mut menu, cv) = fixture(false, &[]);
        menu.page = MenuPage::Gameplay;
        menu.selected = 1;
        for _ in 0..200 {
            menu.on_key(KeyCode::ArrowRight, &cv);
        }
        assert_eq!(cv.get_f32("sensitivity"), Some(30.0));
        for _ in 0..200 {
            menu.on_key(KeyCode::ArrowLeft, &cv);
        }
        assert_eq!(cv.get_f32("sensitivity"), Some(0.5));
    }

    #[test]
    fn gameplay_invert_pitch_toggles_sign() {
        let (mut menu, cv) = fixture(false, &[]);
        // Sub-page Gameplay : index 3 = INVERT PITCH (BACK=0, sens=1, FOV=2, invert=3)
        menu.page = MenuPage::Gameplay;
        menu.selected = 3;
        menu.on_key(KeyCode::Enter, &cv);
        assert!(cv.get_f32("m_pitch").unwrap() < 0.0);
        menu.on_key(KeyCode::Enter, &cv);
        assert!(cv.get_f32("m_pitch").unwrap() > 0.0);
    }

    #[test]
    fn resolutions_include_21_9_and_32_9() {
        // Vérifie qu'on couvre bien les ratios ultra-wide.
        let has_21_9 = RESOLUTIONS
            .iter()
            .any(|&(w, h, _)| ((w as f32 / h as f32) - 21.0 / 9.0).abs() < 0.05);
        let has_32_9 = RESOLUTIONS
            .iter()
            .any(|&(w, h, _)| ((w as f32 / h as f32) - 32.0 / 9.0).abs() < 0.05);
        assert!(has_21_9, "RESOLUTIONS doit contenir au moins un 21:9");
        assert!(has_32_9, "RESOLUTIONS doit contenir au moins un 32:9");
    }

    #[test]
    fn ultrawide_specific_modes_present() {
        // Couverture explicite des résolutions UW les plus communes.
        let has = |w: u32, h: u32| RESOLUTIONS.iter().any(|&(rw, rh, _)| rw == w && rh == h);
        assert!(has(3440, 1440), "manque le 3440×1440 (UWQHD 21:9)");
        assert!(has(2560, 1080), "manque le 2560×1080 (UW 21:9)");
        assert!(has(5120, 1440), "manque le 5120×1440 (DQHD 32:9)");
    }

    #[test]
    fn set_window_size_matches_uw_preset() {
        let (mut menu, _) = fixture(false, &[]);
        // Si la fenêtre boot en 3440×1440, on doit retomber sur l'UWQHD.
        menu.set_window_size(3440, 1440);
        let (w, h, _) = RESOLUTIONS[menu.resolution_idx];
        assert_eq!((w, h), (3440, 1440));
        // Idem sur 5120×1440 (32:9).
        menu.set_window_size(5120, 1440);
        let (w, h, _) = RESOLUTIONS[menu.resolution_idx];
        assert_eq!((w, h), (5120, 1440));
    }

    #[test]
    fn video_resolution_cycles() {
        let (mut menu, cv) = fixture(false, &[]);
        menu.page = MenuPage::Video;
        menu.selected = 1;
        let initial = menu.resolution_idx;
        menu.on_key(KeyCode::ArrowRight, &cv);
        assert_eq!(menu.resolution_idx, (initial + 1) % RESOLUTIONS.len());
        menu.on_key(KeyCode::ArrowLeft, &cv);
        menu.on_key(KeyCode::ArrowLeft, &cv);
        assert_eq!(
            menu.resolution_idx,
            (initial + RESOLUTIONS.len() - 1) % RESOLUTIONS.len()
        );
    }

    #[test]
    fn video_apply_emits_action() {
        let (mut menu, cv) = fixture(false, &[]);
        menu.page = MenuPage::Video;
        menu.resolution_idx = 2; // 1920×1080
        // index 5 = APPLY (BACK=0, res=1, fs=2, vsync=3, bloom=4, apply=5)
        menu.selected = 5;
        let act = menu.on_key(KeyCode::Enter, &cv);
        assert_eq!(act, MenuAction::ApplyResolution { width: 1920, height: 1080 });
    }

    #[test]
    fn video_fullscreen_toggle_emits() {
        let (mut menu, cv) = fixture(false, &[]);
        menu.page = MenuPage::Video;
        menu.selected = 2;
        let act = menu.on_key(KeyCode::Enter, &cv);
        assert_eq!(act, MenuAction::ToggleFullscreen);
    }

    #[test]
    fn audio_master_volume_adjusts() {
        let (mut menu, cv) = fixture(false, &[]);
        menu.page = MenuPage::Audio;
        menu.selected = 1;
        menu.on_key(KeyCode::ArrowRight, &cv);
        let v = cv.get_f32("s_volume").unwrap();
        assert!((v - 0.85).abs() < 1e-3);
    }

    #[test]
    fn options_navigates_to_subpages() {
        let (mut menu, cv) = fixture(false, &[]);
        menu.page = MenuPage::Options;
        menu.selected = 1; // GAMEPLAY
        menu.on_key(KeyCode::Enter, &cv);
        assert_eq!(menu.page, MenuPage::Gameplay);
    }

    #[test]
    fn escape_from_subpage_goes_to_root() {
        let (mut menu, cv) = fixture(false, &[]);
        menu.open_root();
        menu.page = MenuPage::Options;
        assert_eq!(menu.on_key(KeyCode::Escape, &cv), MenuAction::None);
        assert_eq!(menu.page, MenuPage::Root);
    }

    #[test]
    fn battle_royale_page_starts_a_match_or_free_roam() {
        let (mut menu, cv) = fixture(false, &[]);
        use q3_common::cvar::CvarFlags;
        cv.register("br_zone_bots", "11", CvarFlags::ARCHIVE);
        menu.open_root();
        // ARENA, puis BATTLE ROYALE.
        menu.on_key(KeyCode::ArrowDown, &cv);
        assert_eq!(menu.on_key(KeyCode::Enter, &cv), MenuAction::None);
        assert_eq!(menu.page, MenuPage::BattleRoyale);
        assert_eq!(menu.entries(&cv).len(), menu.item_count());
        // Par défaut : l'île entière, avec son propre nombre de bots.
        assert_eq!(BR_ZONES[menu.br_zone_idx].1, "island");
        assert_eq!(menu.br_bots_cvar().0, "br_island_crowd");
        menu.selected = 1;
        menu.on_key(KeyCode::ArrowRight, &cv);
        menu.on_key(KeyCode::ArrowRight, &cv);
        assert_eq!(BR_ZONES[menu.br_zone_idx].1, "hermitage");
        // Bots : bornés à 1..=99.
        menu.selected = 2;
        menu.on_key(KeyCode::ArrowRight, &cv);
        assert_eq!(cv.get_i32("br_zone_bots"), Some(12));
        for _ in 0..200 {
            menu.on_key(KeyCode::ArrowRight, &cv);
        }
        assert_eq!(cv.get_i32("br_zone_bots"), Some(99));
        menu.selected = 3;
        let act = menu.on_key(KeyCode::Enter, &cv);
        assert_eq!(act, MenuAction::StartBattleRoyale(Some("hermitage".into())));
        assert!(!menu.open);
        menu.open = true;
        menu.selected = 4;
        assert_eq!(menu.on_key(KeyCode::Enter, &cv), MenuAction::StartBattleRoyale(None));
    }

    #[test]
    fn root_offers_the_trailer_and_every_page_lays_out_its_items() {
        let (mut menu, cv) = fixture(false, &["maps/a.bsp"]);
        menu.open_root();
        menu.selected = 2;
        assert_eq!(menu.on_key(KeyCode::Enter, &cv), MenuAction::PlayTrailer);
        for page in [
            MenuPage::Root,
            MenuPage::Play,
            MenuPage::Options,
            MenuPage::Gameplay,
            MenuPage::Video,
            MenuPage::Audio,
            MenuPage::MapDownloader,
            MenuPage::BattleRoyale,
        ] {
            menu.page = page;
            for (w, h) in [(1280.0, 720.0), (1920.0, 1080.0), (3840.0, 1080.0)] {
                let rects = menu.layout(w, h);
                assert_eq!(rects.len(), menu.item_count(), "{page:?}");
                assert!(menu.entries(&cv).len() >= rects.len(), "{page:?}");
                // Tout tient à l'écran, sans chevauchement.
                for pair in rects.windows(2) {
                    assert!(pair[1].y >= pair[0].y + pair[0].h, "{page:?} {w}x{h}");
                }
                let last = rects.last().unwrap();
                assert!(last.x >= 0.0 && last.x + last.w <= w && last.y + last.h < h - 60.0, "{page:?} {w}x{h}");
            }
        }
        assert_eq!(Menu::wrap("one two three four", |l| l.len() <= 9), vec!["one two", "three", "four"]);
    }

    #[test]
    fn sliders_follow_the_mouse_and_every_drop_zone_is_on_the_map() {
        let (mut menu, cv) = fixture(false, &[]);
        menu.open = true;
        menu.page = MenuPage::Gameplay;
        let (w, h) = (1920.0, 1080.0);
        let rect = menu.layout(w, h)[2];
        let (x, width) = Menu::track(&rect, Menu::ui_scale(h));
        let y = rect.y + rect.h * 0.5;
        menu.on_mouse_click(x + width, y, w, h, &cv);
        assert_eq!(cv.get_f32("cg_fov"), Some(130.0));
        // Tenu, il suit la souris même hors de la ligne ; lâché, plus rien.
        menu.on_mouse_move(x + width * 0.5, y + 300.0, w, h, &cv);
        assert_eq!(cv.get_f32("cg_fov"), Some(95.0));
        menu.on_mouse_release();
        menu.on_mouse_move(x, y, w, h, &cv);
        assert_eq!(cv.get_f32("cg_fov"), Some(95.0));
        for (label, key) in BR_ZONES {
            assert_eq!(menu.place(key).is_none(), matches!(*key, "island" | "random"), "{label}");
        }
    }

    #[test]
    fn mouse_click_loads_map() {
        let (mut menu, cv) = fixture(false, &["maps/dm1.bsp", "maps/dm2.bsp"]);
        menu.open_root();
        menu.page = MenuPage::Play;
        let rects = menu.layout(1280.0, 720.0);
        // rects[1] = première map après BACK
        let r = rects[1];
        let action = menu.on_mouse_click(r.x + r.w * 0.5, r.y + r.h * 0.5, 1280.0, 720.0, &cv);
        assert_eq!(action, MenuAction::LoadMap("maps/dm1.bsp".into()));
    }

    #[test]
    fn scroll_keeps_selection_in_view() {
        let mut maps: Vec<String> = (0..30).map(|i| format!("maps/m{i}.bsp")).collect();
        let cv = CvarRegistry::new();
        let mut menu = Menu::new(std::mem::take(&mut maps), false);
        menu.page = MenuPage::Play;
        // Sélectionne le dernier item (index = 30)
        menu.selected = 30;
        menu.ensure_scroll_in_view();
        // map_idx = 29 ; window 14 ; scroll = 29 + 1 - 14 = 16
        assert_eq!(menu.play_scroll, 16);
        // Navigation vers le haut → scroll remonte
        menu.selected = 1;
        menu.ensure_scroll_in_view();
        assert_eq!(menu.play_scroll, 0);
        let _ = cv;
    }
}
