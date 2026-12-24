//! Touchstone reader: a line state machine that collects the header and the
//! numeric tokens, then assembles frequency points.

use super::{
    FrequencyUnit, MatrixFormat, NumberFormat, TouchstoneError, TwoPortOrder, entry_positions,
};
use crate::matrix::CMatrix;
use crate::network::{NetworkData, ParameterKind};

/// Default option-line reference resistance, ohms.
const DEFAULT_R_OHM: f64 = 50.0;

/// Parses Touchstone text. `ports_hint` is required for version 1 files
/// (it normally comes from the file extension) and, when given, must agree
/// with `[Number of Ports]` in version 2 files. Z comes back in ohms, Y in
/// siemens.
pub fn parse(text: &str, ports_hint: Option<usize>) -> Result<NetworkData, TouchstoneError> {
    let mut state = State::default();
    for (index, raw) in text.lines().enumerate() {
        state.line(index + 1, raw)?;
        if state.phase == Phase::Done {
            break;
        }
    }
    state.finish(ports_hint)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum Phase {
    #[default]
    Header,
    Reference,
    Data,
    Done,
}

#[derive(Clone, Copy, Debug)]
struct OptionLine {
    unit: FrequencyUnit,
    kind: ParameterKind,
    format: NumberFormat,
    r_ohm: f64,
}

#[derive(Clone, Copy, Debug)]
struct Token {
    value: f64,
    line: usize,
    line_start: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keyword {
    Version,
    NumberOfPorts,
    TwoPortDataOrder,
    NumberOfFrequencies,
    NumberOfNoiseFrequencies,
    Reference,
    MatrixFormat,
    MixedModeOrder,
    NetworkData,
    NoiseData,
    End,
}

const KEYWORDS: [(&str, Keyword); 11] = [
    ("version", Keyword::Version),
    ("number of ports", Keyword::NumberOfPorts),
    ("two-port data order", Keyword::TwoPortDataOrder),
    ("number of frequencies", Keyword::NumberOfFrequencies),
    (
        "number of noise frequencies",
        Keyword::NumberOfNoiseFrequencies,
    ),
    ("reference", Keyword::Reference),
    ("matrix format", Keyword::MatrixFormat),
    ("mixed-mode order", Keyword::MixedModeOrder),
    ("network data", Keyword::NetworkData),
    ("noise data", Keyword::NoiseData),
    ("end", Keyword::End),
];

#[derive(Debug, Default)]
struct State {
    phase: Phase,
    version_2: bool,
    option: Option<OptionLine>,
    ports: Option<usize>,
    order: Option<TwoPortOrder>,
    frequencies: Option<usize>,
    reference: Option<Vec<f64>>,
    matrix: Option<MatrixFormat>,
    network_data_seen: bool,
    tokens: Vec<Token>,
}

fn syntax(line: usize, message: impl Into<String>) -> TouchstoneError {
    TouchstoneError::Syntax {
        line,
        message: message.into(),
    }
}

fn number(line: usize, token: &str) -> Result<f64, TouchstoneError> {
    token
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| syntax(line, format!("`{token}` is not a finite number")))
}

fn count(line: usize, args: &str) -> Result<usize, TouchstoneError> {
    args.trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| syntax(line, format!("`{}` is not a positive integer", args.trim())))
}

impl State {
    fn line(&mut self, line: usize, raw: &str) -> Result<(), TouchstoneError> {
        let content = raw.split('!').next().unwrap_or_default().trim();
        if content.is_empty() {
            return Ok(());
        }
        if let Some(rest) = content.strip_prefix('[') {
            return self.keyword(line, rest);
        }
        if let Some(rest) = content.strip_prefix('#') {
            return self.option_line(line, rest);
        }
        self.numbers(line, content)
    }

    fn numbers(&mut self, line: usize, content: &str) -> Result<(), TouchstoneError> {
        match self.phase {
            Phase::Reference => self.reference_values(line, content),
            Phase::Data => self.push_tokens(line, content),
            Phase::Header if !self.version_2 && self.option.is_some() => {
                self.phase = Phase::Data;
                self.push_tokens(line, content)
            }
            _ => Err(syntax(
                line,
                "data before the option line or [Network Data]",
            )),
        }
    }

    fn push_tokens(&mut self, line: usize, content: &str) -> Result<(), TouchstoneError> {
        for (k, token) in content.split_whitespace().enumerate() {
            self.tokens.push(Token {
                value: number(line, token)?,
                line,
                line_start: k == 0,
            });
        }
        Ok(())
    }

    fn option_line(&mut self, line: usize, rest: &str) -> Result<(), TouchstoneError> {
        if self.option.is_some() {
            return Err(syntax(line, "second option line"));
        }
        if self.phase != Phase::Header || (self.version_2 && self.ports.is_some()) {
            return Err(syntax(line, "option line out of place"));
        }
        self.option = Some(parse_option_line(line, rest)?);
        Ok(())
    }

    fn keyword(&mut self, line: usize, rest: &str) -> Result<(), TouchstoneError> {
        let (name, args) = rest
            .split_once(']')
            .ok_or_else(|| syntax(line, "keyword without closing `]`"))?;
        let name = name.to_ascii_lowercase();
        let keyword = KEYWORDS
            .iter()
            .find(|(k, _)| *k == name)
            .map(|&(_, kw)| kw)
            .ok_or_else(|| TouchstoneError::Unsupported {
                line,
                what: format!("keyword [{name}]"),
            })?;
        if keyword == Keyword::Version {
            return self.version(line, args);
        }
        if !self.version_2 {
            return Err(syntax(line, "keywords need [Version] 2.0 first"));
        }
        if self.phase == Phase::Reference {
            return Err(syntax(line, "[Reference] has too few values"));
        }
        self.dispatch(keyword, line, args)
    }

    fn version(&mut self, line: usize, args: &str) -> Result<(), TouchstoneError> {
        if self.version_2 || self.option.is_some() || self.phase != Phase::Header {
            return Err(syntax(line, "[Version] must come first, once"));
        }
        if args.trim() != "2.0" {
            return Err(TouchstoneError::Unsupported {
                line,
                what: format!("version `{}`", args.trim()),
            });
        }
        self.version_2 = true;
        Ok(())
    }

    fn dispatch(&mut self, kw: Keyword, line: usize, args: &str) -> Result<(), TouchstoneError> {
        if self.phase != Phase::Header && !matches!(kw, Keyword::NoiseData | Keyword::End) {
            return Err(syntax(line, "keyword after [Network Data]"));
        }
        match kw {
            Keyword::NumberOfPorts => {
                if self.option.is_none() {
                    return Err(syntax(line, "[Number of Ports] before the option line"));
                }
                set_once(&mut self.ports, count(line, args)?, line)
            }
            Keyword::NumberOfFrequencies => {
                set_once(&mut self.frequencies, count(line, args)?, line)
            }
            Keyword::NumberOfNoiseFrequencies => count(line, args).map(|_| ()),
            _ => self.dispatch_more(kw, line, args),
        }
    }

    fn dispatch_more(
        &mut self,
        kw: Keyword,
        line: usize,
        args: &str,
    ) -> Result<(), TouchstoneError> {
        match kw {
            Keyword::TwoPortDataOrder => set_once(&mut self.order, parse_order(line, args)?, line),
            Keyword::MatrixFormat => set_once(&mut self.matrix, parse_matrix(line, args)?, line),
            Keyword::Reference => self.reference_start(line, args),
            Keyword::NetworkData => {
                self.network_data_seen = true;
                self.phase = Phase::Data;
                Ok(())
            }
            Keyword::NoiseData | Keyword::End => {
                self.phase = Phase::Done;
                Ok(())
            }
            _ => Err(TouchstoneError::Unsupported {
                line,
                what: "mixed-mode data".to_owned(),
            }),
        }
    }

    fn reference_start(&mut self, line: usize, args: &str) -> Result<(), TouchstoneError> {
        if self.ports.is_none() {
            return Err(syntax(line, "[Reference] before [Number of Ports]"));
        }
        if self.reference.is_some() {
            return Err(syntax(line, "second [Reference]"));
        }
        self.reference = Some(Vec::new());
        self.phase = Phase::Reference;
        self.reference_values(line, args)
    }

    fn reference_values(&mut self, line: usize, content: &str) -> Result<(), TouchstoneError> {
        let n = self.ports.unwrap_or(0);
        let values = self.reference.get_or_insert_with(Vec::new);
        for token in content.split_whitespace() {
            values.push(number(line, token)?);
        }
        if values.len() > n {
            return Err(syntax(line, "[Reference] has more values than ports"));
        }
        if values.len() == n {
            self.phase = Phase::Header;
        }
        Ok(())
    }

    fn finish(self, ports_hint: Option<usize>) -> Result<NetworkData, TouchstoneError> {
        let option = self.option.ok_or(TouchstoneError::Missing("option line"))?;
        let n = self.port_count(ports_hint)?;
        let (order, matrix) = if self.version_2 {
            self.check_v2(n)?;
            (
                self.order.unwrap_or(TwoPortOrder::Order12_21),
                self.matrix.unwrap_or(MatrixFormat::Full),
            )
        } else {
            (TwoPortOrder::Order21_12, MatrixFormat::Full)
        };
        let positions = entry_positions(n, matrix, order);
        let stop_on_decrease = !self.version_2 && n == 2;
        let (freqs, mut mats) = assemble(&self.tokens, &positions, n, option, stop_on_decrease)?;
        if let Some(expected) = self.frequencies.filter(|&k| k != freqs.len()) {
            return Err(TouchstoneError::FrequencyCount {
                expected,
                found: freqs.len(),
            });
        }
        if matrix != MatrixFormat::Full {
            mats.iter_mut().for_each(symmetrize);
        }
        if !self.version_2 {
            mats.iter_mut()
                .for_each(|m| denormalize(m, option.kind, option.r_ohm));
        }
        let reference = self.reference.unwrap_or_else(|| vec![option.r_ohm; n]);
        Ok(NetworkData::new(option.kind, reference, freqs, mats)?)
    }

    fn port_count(&self, hint: Option<usize>) -> Result<usize, TouchstoneError> {
        match (self.version_2, self.ports, hint) {
            (true, None, _) => Err(TouchstoneError::Missing("[Number of Ports]")),
            (true, Some(n), Some(h)) if n != h => Err(syntax(
                0,
                format!("[Number of Ports] {n} disagrees with the file name ({h})"),
            )),
            (true, Some(n), _) => Ok(n),
            (false, _, Some(h)) => Ok(h),
            (false, _, None) => Err(TouchstoneError::PortCountUnknown),
        }
    }

    fn check_v2(&self, n: usize) -> Result<(), TouchstoneError> {
        if !self.network_data_seen {
            return Err(TouchstoneError::Missing("[Network Data]"));
        }
        if self.frequencies.is_none() {
            return Err(TouchstoneError::Missing("[Number of Frequencies]"));
        }
        if self.phase == Phase::Reference {
            return Err(syntax(0, "[Reference] has too few values"));
        }
        match (n == 2, self.order.is_some()) {
            (true, false) => Err(TouchstoneError::Missing("[Two-Port Data Order]")),
            (false, true) => Err(syntax(0, "[Two-Port Data Order] on a file without 2 ports")),
            _ => Ok(()),
        }
    }
}

fn set_once<T>(slot: &mut Option<T>, value: T, line: usize) -> Result<(), TouchstoneError> {
    if slot.is_some() {
        return Err(syntax(line, "keyword given twice"));
    }
    *slot = Some(value);
    Ok(())
}

fn parse_order(line: usize, args: &str) -> Result<TwoPortOrder, TouchstoneError> {
    match args.trim() {
        "12_21" => Ok(TwoPortOrder::Order12_21),
        "21_12" => Ok(TwoPortOrder::Order21_12),
        other => Err(syntax(line, format!("two-port order `{other}`"))),
    }
}

fn parse_matrix(line: usize, args: &str) -> Result<MatrixFormat, TouchstoneError> {
    match args.trim().to_ascii_lowercase().as_str() {
        "full" => Ok(MatrixFormat::Full),
        "lower" => Ok(MatrixFormat::Lower),
        "upper" => Ok(MatrixFormat::Upper),
        other => Err(syntax(line, format!("matrix format `{other}`"))),
    }
}

fn unit_token(token: &str) -> Option<FrequencyUnit> {
    [
        FrequencyUnit::Hz,
        FrequencyUnit::KHz,
        FrequencyUnit::MHz,
        FrequencyUnit::GHz,
    ]
    .into_iter()
    .find(|u| u.token().eq_ignore_ascii_case(token))
}

fn format_token(token: &str) -> Option<NumberFormat> {
    [
        NumberFormat::RealImaginary,
        NumberFormat::MagnitudeAngle,
        NumberFormat::DecibelAngle,
    ]
    .into_iter()
    .find(|f| f.token().eq_ignore_ascii_case(token))
}

fn kind_token(line: usize, token: &str) -> Result<Option<ParameterKind>, TouchstoneError> {
    if token.eq_ignore_ascii_case("g") || token.eq_ignore_ascii_case("h") {
        return Err(TouchstoneError::Unsupported {
            line,
            what: format!("{} parameters", token.to_ascii_uppercase()),
        });
    }
    Ok([ParameterKind::S, ParameterKind::Y, ParameterKind::Z]
        .into_iter()
        .find(|k| k.letter().eq_ignore_ascii_case(token)))
}

fn parse_option_line(line: usize, rest: &str) -> Result<OptionLine, TouchstoneError> {
    let mut option = OptionLine {
        unit: FrequencyUnit::GHz,
        kind: ParameterKind::S,
        format: NumberFormat::MagnitudeAngle,
        r_ohm: DEFAULT_R_OHM,
    };
    let mut tokens = rest.split_whitespace();
    while let Some(token) = tokens.next() {
        apply_option(&mut option, line, token, &mut tokens)?;
    }
    Ok(option)
}

/// Applies one option-line token; `R` consumes the next token too.
fn apply_option<'a>(
    option: &mut OptionLine,
    line: usize,
    token: &str,
    rest: &mut impl Iterator<Item = &'a str>,
) -> Result<(), TouchstoneError> {
    if let Some(unit) = unit_token(token) {
        option.unit = unit;
        return Ok(());
    }
    if let Some(format) = format_token(token) {
        option.format = format;
        return Ok(());
    }
    if let Some(kind) = kind_token(line, token)? {
        option.kind = kind;
        return Ok(());
    }
    if token.eq_ignore_ascii_case("r") {
        option.r_ohm = reference_resistance(line, rest.next())?;
        return Ok(());
    }
    Err(syntax(line, format!("unknown option `{token}`")))
}

/// The value after `R` on the option line.
fn reference_resistance(line: usize, token: Option<&str>) -> Result<f64, TouchstoneError> {
    let value = number(
        line,
        token.ok_or_else(|| syntax(line, "`R` without a value"))?,
    )?;
    if value > 0.0 {
        Ok(value)
    } else {
        Err(syntax(line, "reference resistance must be positive"))
    }
}

/// Groups tokens into frequency points.
fn assemble(
    tokens: &[Token],
    positions: &[(usize, usize)],
    n: usize,
    option: OptionLine,
    stop_on_decrease: bool,
) -> Result<(Vec<f64>, Vec<CMatrix>), TouchstoneError> {
    let per = 1 + 2 * positions.len();
    let (mut freqs, mut mats) = (Vec::new(), Vec::new());
    let mut at = 0;
    while let Some(head) = tokens.get(at) {
        let f = head.value * option.unit.hertz();
        if stop_on_decrease && freqs.last().is_some_and(|&last| f <= last) {
            break; // version 1 two-port noise parameters follow
        }
        if !head.line_start {
            return Err(syntax(
                head.line,
                "frequency value not at the start of a line",
            ));
        }
        let point = tokens
            .get(at..at + per)
            .ok_or_else(|| syntax(head.line, "data ends inside a frequency point"))?;
        let mut m = CMatrix::zeros(n);
        for (k, &(i, j)) in positions.iter().enumerate() {
            let (a, b) = (point[1 + 2 * k].value, point[2 + 2 * k].value);
            m.set(i, j, option.format.decode(a, b));
        }
        freqs.push(f);
        mats.push(m);
        at += per;
    }
    Ok((freqs, mats))
}

/// Copies the stored triangle onto the other.
fn symmetrize(m: &mut CMatrix) {
    for i in 0..m.n() {
        for j in 0..i {
            let (lower, upper) = (m.get(i, j), m.get(j, i));
            let v = if lower.norm() == 0.0 { upper } else { lower };
            m.set(i, j, v);
            m.set(j, i, v);
        }
    }
}

/// Version 1 Z and Y data are normalised to the option-line `R`.
fn denormalize(m: &mut CMatrix, kind: ParameterKind, r: f64) {
    *m = match kind {
        ParameterKind::S => return,
        ParameterKind::Z => m.map(|v| v * r),
        ParameterKind::Y => m.map(|v| v / r),
    };
}
