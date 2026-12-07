//! Built as a standalone example against the exact RustMage catalogue revision.
use rustmage::{CATALOGUE_VERSION, Card};
use rustmage_core::cards::{
    ActivationGuard, ActivationOrigin, AdditionalCost, AmountValue, CastRelation, CountZone,
    CreatureFilter, CreaturePowerDamageRecipients, Effect, EffectChoiceKind, EquipmentSpec,
    Instruction, Keywords, LibraryPickDestination, PlayerSet, ReplacementSpec, StatValue,
    StaticAbilityFragment, StepGuard, TargetPlan, TargetRule, TargetSpec, TargetZone,
    TriggerCondition, generated::catalogue,
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, env, error::Error, fmt::Debug, fs::File, io::BufWriter};

fn target_zone(zone: TargetZone) -> &'static str {
    match zone {
        TargetZone::Battlefield => "battlefield",
        TargetZone::Graveyard => "graveyard",
    }
}

fn rule_zones(rule: TargetRule, zones: &mut BTreeSet<&'static str>) {
    use TargetRule::*;
    let zone = match rule {
        OtherThanEventObject { base, .. }
        | ManaValueExactly { base, .. }
        | ManaValueAtMost { base, .. }
        | Grouped { base, .. }
        | Filtered { base, .. } => return rule_zones(*base, zones),
        Union(rules) => {
            for rule in rules {
                rule_zones(*rule, zones);
            }
            return;
        }
        None => return,
        Object { zone, .. } | DamagedPlayerObject { zone, .. } => target_zone(zone),
        Creature | CreatureOrVehicle { .. } | DefendingCreature | DamagedPlayerPermanent { .. } => {
            "battlefield"
        }
        GraveCreatureEnteredThisTurn
        | GraveCreatureSourcePower { .. }
        | GraveCreaturePower { .. }
        | DamagedPlayerNonlandPermanentCard => "graveyard",
        LinkedExileCreature { .. }
        | FaceUpExiledCard { .. }
        | OwnedExileWithFlashback
        | ExileWithWarp => "exile",
        Player { .. } => "player",
        Any => "any",
        Spell
        | YourSpell
        | SingleTargetStackObject
        | Ability
        | YourAbility
        | TriggeredAbility { .. }
        | YourSpellKinds { .. }
        | YourAbilityFromSourceKinds { .. }
        | CreatureOrLegendarySpell
        | SpellTargetsControlledArtifactOrCreature
        | SpellKinds { .. }
        | SpellKindsControlled { .. }
        | SpellCharacteristics { .. } => "stack",
    };
    zones.insert(zone);
}

fn battlefield_own_only(rule: TargetRule) -> bool {
    use TargetRule::*;
    match rule {
        OtherThanEventObject { base, .. }
        | ManaValueExactly { base, .. }
        | ManaValueAtMost { base, .. }
        | Grouped { base, .. }
        | Filtered { base, .. } => battlefield_own_only(*base),
        Union(rules) => !rules.is_empty() && rules.iter().all(|rule| battlefield_own_only(*rule)),
        Object {
            zone: TargetZone::Battlefield,
            relation,
            ..
        }
        | CreatureOrVehicle { relation } => relation == 0,
        _ => false,
    }
}

fn target_selector(rule: TargetRule) -> Value {
    use TargetRule::*;
    match rule {
        Object {
            zone,
            kinds,
            relation,
            other,
            nonland,
            tapped,
            min_mana,
            max_mana,
        } => json!({
            "kind": "Object", "zone": target_zone(zone), "kinds": kinds, "relation": relation,
            "other": other, "nonland": nonland, "tapped": tapped,
            "min_mana": min_mana, "max_mana": max_mana,
        }),
        Creature => {
            json!({ "kind": "Creature", "zone": "battlefield", "kinds": 1, "relation": -1 })
        }
        CreatureOrVehicle { relation } => {
            json!({ "kind":"CreatureOrVehicle", "relation": relation })
        }
        Any => json!({ "kind": "Any" }),
        Spell => json!({ "kind": "Spell" }),
        YourSpell => json!({ "kind": "YourSpell" }),
        SpellKinds { kinds, excluded } => {
            json!({ "kind": "SpellKinds", "kinds": kinds, "excluded": excluded })
        }
        ManaValueExactly { base, .. }
        | ManaValueAtMost { base, .. }
        | OtherThanEventObject { base, .. }
        | Grouped { base, .. }
        | Filtered { base, .. } => json!({ "kind": "Restricted", "base": target_selector(*base) }),
        Union(rules) => {
            json!({ "kind": "Union", "selectors": rules.iter().map(|&r|target_selector(r)).collect::<Vec<_>>() })
        }
        _ => json!({ "kind": "Other" }),
    }
}

fn branch(targets: TargetPlan, program: &[Instruction]) -> Value {
    let specs = match &targets {
        TargetPlan::Single(spec) if spec.max == 0 => &[],
        TargetPlan::Single(spec) => std::slice::from_ref(spec),
        TargetPlan::Groups(specs) => specs,
    };
    let mut target_zones = BTreeSet::new();
    let target_groups = specs
        .iter()
        .map(|TargetSpec { rule, min, max }| {
            let mut zones = BTreeSet::new();
            rule_zones(*rule, &mut zones);
            target_zones.extend(zones.iter().copied());
            json!({
                "zones": zones, "minimum": min, "maximum": max,
                "own_only": battlefield_own_only(*rule), "selector": target_selector(*rule),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "target_zones": target_zones, "target_groups": target_groups,
        "program": program.iter().map(instruction).collect::<Vec<_>>(),
    })
}

fn name(value: impl Debug) -> String {
    format!("{value:?}")
}

fn amount(value: AmountValue) -> Value {
    match value {
        AmountValue::Fixed(fixed) => json!(fixed),
        AmountValue::ChosenX => json!({"kind":"ChosenX"}),
        AmountValue::Stat(StatValue::Count(filter)) => json!({
            "kind": "Count", "zone": if filter.zone == CountZone::Battlefield { "Battlefield" } else { "Other" },
            "relation": filter.relation, "kinds": filter.kind, "exclude": filter.exclude,
            "subtype": filter.subtype, "other": filter.other, "basic": filter.basic, "cards_only": filter.cards_only
        }),
        _ => json!({ "kind": "Other" }),
    }
}

fn creature_filter(filter: CreatureFilter) -> Value {
    let CreatureFilter {
        relation,
        other,
        subtype,
        keyword,
        attacking,
        tokens,
        artifact,
    } = filter;
    json!({ "relation": relation, "other": other, "subtype": subtype, "keyword": keyword,
        "attacking": attacking, "tokens": tokens, "artifact": artifact })
}

fn signed_stat(stat: i128) -> Option<i64> {
    i64::try_from(stat).ok()
}

fn with_role(mut instruction: Value, token: Card) -> Value {
    let catalogue = catalogue();
    let definition = catalogue.definitions[token.index()];
    let rules = catalogue.rules[token.index()].extras;
    let aura = rules.aura;
    let bonus = aura.map(|aura| aura.bonus);
    let has_other_effects = !definition.triggers.is_empty()
        || !definition.activated.is_empty()
        || !rules.live_static_effects.is_empty()
        || !rules.static_modifiers.is_empty()
        || rules.base_stat_setter.is_some()
        || rules
            .static_ability_groups
            .iter()
            .flat_map(|group| group.fragments)
            .any(|fragment| {
                !matches!(
                    fragment,
                    StaticAbilityFragment::AttachmentStats(_)
                        | StaticAbilityFragment::AttachmentKeywords(_)
                )
            });
    instruction["token"] = json!(token.identity());
    instruction["role"] = json!(rules.role.map(name));
    instruction["power"] = json!(bonus.and_then(|value| signed_stat(value.stats.power)));
    instruction["toughness"] = json!(bonus.and_then(|value| signed_stat(value.stats.toughness)));
    instruction["keywords"] = json!(bonus.map(|value| value.keywords));
    instruction["aura_kinds"] = json!(aura.map(|spec| spec.kinds));
    instruction["aura_relation"] = json!(aura.map(|spec| spec.relation));
    instruction["token_colors"] = json!(token.colors());
    instruction["has_other_effects"] = json!(has_other_effects);
    instruction
}

macro_rules! op {
    ($variant:ident $(, $field:ident : $value:expr)* $(,)?) => {
        json!({ "op": stringify!($variant) $(, stringify!($field): $value)* })
    };
}

fn instruction(step: &Instruction) -> Value {
    use Instruction::*;
    match *step {
        Destroy => op!(Destroy),
        Exile => op!(Exile),
        ExileAllTargets => op!(ExileAllTargets),
        ReturnToHand => op!(ReturnToHand),
        Counter => op!(Counter),
        Untap => op!(Untap),
        Scry(value) => op!(Scry, amount: value),
        Discard(players, value) => op!(Discard, players: name(players), amount: value),
        DiscardHand(players) => op!(DiscardHand, players: name(players)),
        DiscardHandRememberCount(players) => op!(DiscardHandRememberCount, players: name(players)),
        DrawPowerOfTwoChosenX(players) => op!(DrawPowerOfTwoChosenX, players: name(players)),
        LoseLife(players, value) => op!(LoseLife, players: name(players), amount: value),
        LoseLifeScaled(players, value) => {
            op!(LoseLifeScaled, players: name(players), amount: amount(value))
        }
        SacrificeSource => op!(SacrificeSource),
        TransformSource => op!(TransformSource),
        SearchTargetPlayer(_) => op!(SearchTargetPlayer),
        SelectLibraryTo(spec) => {
            op!(SelectLibraryTo, to_hand: spec.destination == LibraryPickDestination::Hand)
        }
        GrantUntilEndTurn { ability } => op!(GrantUntilEndTurn, ability: ability),
        ExileBattlefieldUntilSourceLeaves { filters } => {
            op!(ExileBattlefieldUntilSourceLeaves, filters: filters)
        }
        GrowEventPowerToughnessDifference => op!(GrowEventPowerToughnessDifference),
        PutCreatureCountersAndRemember {
            filter,
            kind,
            amount,
        } => {
            op!(PutCreatureCountersAndRemember, filter: creature_filter(filter), kind: kind, amount: amount)
        }
        PutPermanentGroupCounters {
            filters,
            kind,
            amount,
        } => op!(PutPermanentGroupCounters, filters: filters, kind: kind, amount: amount),
        AnimateEarthbendTargets => op!(AnimateEarthbendTargets),
        RegisterEarthbendReturn => op!(RegisterEarthbendReturn),
        Surveil(value) => op!(Surveil, amount: value),
        AddMana(_) => op!(AddMana),
        GiveGift => op!(GiveGift),
        May { skip } => op!(May, skip: skip),
        MayDraw { skip } => op!(MayDraw, skip: skip),
        MayPlayer { player, skip } => op!(MayPlayer, player: name(player), skip: skip),
        DelayTargetEvent { event, ability } => {
            op!(DelayTargetEvent, event: name(event), ability: ability)
        }
        DrawScaled(players, value) => {
            op!(DrawScaled, players: name(players), amount: amount(value))
        }
        DamageForExcess(value) => op!(DamageForExcess, amount: amount(value)),
        DamageByTargetPower { power_group } => op!(DamageByTargetPower, power_group: power_group),
        DamagePlayerPermanents {
            players,
            kinds,
            amount: value,
        } => {
            op!(DamagePlayerPermanents, players: name(players), kinds: kinds, amount: amount(value))
        }
        DamagePlayersAndTheirCreatures {
            players,
            amount: value,
        } => op!(DamagePlayersAndTheirCreatures, scope: "PlayerCreatures", players: name(players),
            kinds: 1, amount: amount(value), include_players: true),
        AirbendTargets => op!(AirbendTargets, move: "Exile", scope: "Targets", recast: true),
        AirbendOtherCreatures => {
            op!(AirbendOtherCreatures, move: "Exile", scope: "CreatureSet", recast: true)
        }
        DestroyTargetsRememberCreatureCards => {
            op!(DestroyTargetsRememberCreatureCards, move: "Destroy", scope: "Targets")
        }
        ShuffleTargetIntoLibrary => {
            op!(ShuffleTargetIntoLibrary, move: "ShuffleIntoLibrary", scope: "Targets")
        }
        RemoveAbilitiesThenDestroyCreaturesManaAtMost(value) => {
            op!(RemoveAbilitiesThenDestroyCreaturesManaAtMost, move: "Destroy", scope: "CreatureSet",
                max_mana: amount(value), remove_abilities: true)
        }
        SacrificeCreaturesExceptEachPlayersChoice(maximum) => {
            op!(SacrificeCreaturesExceptEachPlayersChoice, move: "Sacrifice", scope: "CreatureSet",
                kept_total_power: signed_stat(maximum))
        }
        KeepSharedCreatureTypes => op!(KeepSharedCreatureTypes, move: "Sacrifice",
            scope: "CreatureSet", players: "Each", selection: "KeepSharedCreatureTypes"),
        DestroyAndCreateForController { token, amount } => {
            op!(DestroyAndCreateForController, token: token.identity(), amount: amount)
        }
        DestroyThenRememberControlledOrToken => op!(DestroyThenRememberControlledOrToken),
        DestroyTargetsAtMostPower(maximum) => op!(DestroyTargetsAtMostPower, maximum: maximum),
        DestroyTargetsAtMostManaValue(value) => {
            op!(DestroyTargetsAtMostManaValue, maximum: amount(value))
        }
        DestroyAllCreaturesRememberOwned => op!(DestroyAllCreaturesRememberOwned),
        ChooseManaValueParityDestroyCreatures => op!(ChooseManaValueParityDestroyCreatures),
        ChooseNumberDestroyPowerAtLeast { minimum, maximum } => {
            op!(ChooseNumberDestroyPowerAtLeast, minimum: minimum, maximum: maximum)
        }
        ReturnNonlandNontokenPermanents => op!(ReturnNonlandNontokenPermanents),
        SacrificeGreatestPower => op!(SacrificeGreatestPower),
        OwnerLibrary => op!(OwnerLibrary),
        OwnerLibrarySecondFromTop => op!(OwnerLibrarySecondFromTop),
        OwnerLibraryNthFromTop(depth) => op!(OwnerLibraryNthFromTop, depth: depth),
        ExileTargetAndSearchItsController => op!(ExileTargetAndSearchItsController),
        MultiplyTargetStats { factor } => op!(MultiplyTargetStats, factor: factor),
        PutPermanentCountersScaled {
            filters,
            kind,
            amount: value,
        } => op!(PutPermanentCountersScaled, filters: filters, kind: kind, amount: amount(value)),
        Damage(value) => op!(Damage, amount: value),
        DamageScaled(value) => op!(DamageScaled, amount: amount(value)),
        DamageDivided { total } => op!(DamageDivided, total: total),
        DamageDividedScaled(value) => op!(DamageDividedScaled, amount: amount(value)),
        DamageByGroup { first, other } => op!(DamageByGroup, first: first, other: other),
        DamageTargetAndController {
            damage,
            controller_damage,
        } => op!(DamageTargetAndController, damage: damage, controller_damage: controller_damage),
        DamageWithController {
            damage,
            controller_damage,
        } => op!(DamageWithController, damage: damage, controller_damage: controller_damage),
        DamageWithControllerScaled {
            damage,
            controller_damage,
        } => {
            op!(DamageWithControllerScaled, damage: damage, controller_damage: amount(controller_damage))
        }
        DamagePlayerCreatures { players, amount } => {
            op!(DamagePlayerCreatures, players: name(players), amount: amount)
        }
        DamageBattlefield {
            filters,
            players,
            amount,
        } => op!(DamageBattlefield, filters: filters, players: players.map(name), amount: amount),
        DamageBattlefieldScaled {
            filters,
            amount: value,
        } => op!(DamageBattlefieldScaled, filters: filters, amount: amount(value)),
        DamageBattlefieldAndTargets {
            filters,
            players,
            amount,
            target_amount,
        } => op!(DamageBattlefieldAndTargets, filters: filters, players: players.map(name),
                amount: amount, target_amount: target_amount),
        DamageBattlefieldExceptSubtype {
            filters,
            excluded_subtype,
            players,
            amount,
        } => {
            op!(DamageBattlefieldExceptSubtype, filters: filters, excluded_subtype: excluded_subtype,
                players: players.map(name), amount: amount)
        }
        DamageCreaturesExceptControlledTokens(amount) => {
            op!(DamageCreaturesExceptControlledTokens, amount: amount)
        }
        DamageCreaturesByOutlaw { outlaw, amount } => {
            op!(DamageCreaturesByOutlaw, outlaw: outlaw, amount: amount)
        }
        DamagePlayersScaled(players, value) => {
            op!(DamagePlayersScaled, players: name(players), amount: amount(value))
        }
        Fight { source, recipient } => op!(Fight, source: source, recipient: recipient),
        FightForExcess { source, recipient } => {
            op!(FightForExcess, source: source, recipient: recipient)
        }
        GroupPowerDamage { source, recipient } => {
            op!(GroupPowerDamage, source: source, recipient: recipient)
        }
        GroupsPowerDamage { sources, recipient } => {
            op!(GroupsPowerDamage, sources: sources, recipient: recipient)
        }
        CreaturePowerDamageAny { source, recipient } => {
            op!(CreaturePowerDamageAny, source: source, recipient: recipient)
        }
        CreaturePowerDamageBatch { source, recipients } => {
            let (scope, group) = match recipients {
                CreaturePowerDamageRecipients::OtherCreatures => ("OtherCreatures", None),
                CreaturePowerDamageRecipients::TargetGroup(group) => ("TargetGroup", Some(group)),
                CreaturePowerDamageRecipients::TargetGroupAndSelf(group) => {
                    ("TargetGroupAndSelf", Some(group))
                }
            };
            op!(CreaturePowerDamageBatch, source: source, recipients: name(recipients),
                recipient_scope: scope, recipient_group: group)
        }
        PowerDamage { source, recipient } => op!(PowerDamage, source: source, recipient: recipient),
        ScaledPowerDamage {
            source,
            recipient,
            factor,
        } => op!(ScaledPowerDamage, source: source, recipient: recipient, factor: factor),
        PermanentsDealPowerDamage {
            filters,
            exclude_source,
        } => op!(PermanentsDealPowerDamage, filters: filters, exclude_source: exclude_source),
        PermanentsDealFixedDamage {
            filters,
            exclude_source,
            amount,
        } => {
            op!(PermanentsDealFixedDamage, filters: filters, exclude_source: exclude_source, amount: amount)
        }
        MoveBattlefield { filters, exile } => op!(MoveBattlefield, filters: filters, exile: exile),
        ReturnBattlefield {
            filters,
            attacking,
            players,
        } => {
            op!(ReturnBattlefield, filters: filters, attacking: attacking, players: players.map(name))
        }
        ReturnBattlefieldCountOpposingControllers(filters) => {
            op!(ReturnBattlefieldCountOpposingControllers, filters: filters)
        }
        ReturnCreaturesWithoutSubtype(subtype) => {
            op!(ReturnCreaturesWithoutSubtype, subtype: subtype)
        }
        ReturnCreaturesWithoutSubtypes(subtypes) => {
            op!(ReturnCreaturesWithoutSubtypes, subtypes: subtypes)
        }
        ReturnToHandCounted => op!(ReturnToHandCounted, move: "ReturnToHand", scope: "Targets",
            counts_moves: true),
        ReturnToHandOrSkip { skip } => op!(ReturnToHandOrSkip, skip: skip),
        BlinkUntilEndStep { under_owner } => op!(BlinkUntilEndStep, under_owner: under_owner),
        BlinkGroupTappedUntilEndStep => op!(BlinkGroupTappedUntilEndStep, move: "Exile",
            scope: "Targets", returns: "NextEndStep", returns_tapped: true),
        BlinkExiledTargetsUntilEndStep => op!(BlinkExiledTargetsUntilEndStep),
        BlinkUntilEndStepWithCounter {
            counter,
            actual_exile_only,
        } => {
            op!(BlinkUntilEndStepWithCounter, counter: counter, actual_exile_only: actual_exile_only)
        }
        DestroyTargetsUnlessGreaterCreaturePower => op!(DestroyTargetsUnlessGreaterCreaturePower),
        DestroyCreaturesByToughness { maximum, remember } => {
            op!(DestroyCreaturesByToughness, maximum: amount(maximum), remember: remember)
        }
        DestroyCreaturesWithoutKinds(kinds) => op!(DestroyCreaturesWithoutKinds, kinds: kinds),
        DestroyCreaturesWithPowerAtLeast(minimum) => {
            op!(DestroyCreaturesWithPowerAtLeast, minimum: minimum)
        }
        DestroyManaValue { kinds, maximum } => {
            op!(DestroyManaValue, kinds: kinds, maximum: amount(maximum))
        }
        DestroyManaValueExactly {
            kinds,
            amount: value,
        } => op!(DestroyManaValueExactly, kinds: kinds, amount: amount(value)),
        DestroyCounted { kinds } => op!(DestroyCounted, move: "Destroy", scope: "Targets",
            kinds: kinds, count_kinds: kinds),
        AnimateTargets(spec) => op!(AnimateTargets, subject: "Targets",
            power: spec.base.and_then(|(power, _)| signed_stat(power)),
            toughness: spec.base.and_then(|(_, toughness)| signed_stat(toughness)),
            artifact: spec.artifact, keywords: spec.keywords),
        Grow {
            subject,
            power,
            toughness,
        } => op!(Grow, subject: name(subject), power: power, toughness: toughness),
        GrowScaled {
            subject,
            amount: value,
            power,
            toughness,
        } => {
            op!(GrowScaled, subject: name(subject), amount: amount(value), power: power, toughness: toughness)
        }
        GrowResolved {
            subject,
            value,
            power,
            toughness,
        } => {
            op!(GrowResolved, subject: name(subject), value: name(value), power: power, toughness: toughness)
        }
        GrowPlayerCreatures {
            players,
            power,
            toughness,
        } => op!(GrowPlayerCreatures, players: name(players), power: power, toughness: toughness),
        GrowCreatures {
            filter,
            power,
            toughness,
        } => {
            op!(GrowCreatures, filter: creature_filter(filter), power: power, toughness: toughness)
        }
        GrowPermanentGroup {
            filters,
            power,
            toughness,
        } => op!(GrowPermanentGroup, filters: filters, power: power, toughness: toughness),
        GrowPermanentGroupScaled {
            filters,
            exclude_source,
            amount: value,
        } => {
            op!(GrowPermanentGroupScaled, filters: filters, exclude_source: exclude_source, amount: amount(value))
        }
        GrowFilteredScaled {
            filter,
            amount: value,
            power,
            toughness,
        } => {
            op!(GrowFilteredScaled, filter: name(filter), amount: amount(value), power: power, toughness: toughness)
        }
        GrowCreaturesScaled {
            filter,
            excluding_subtype,
            amount: value,
            power,
            toughness,
        } => {
            op!(GrowCreaturesScaled, filter: creature_filter(filter), excluding_subtype: excluding_subtype,
                amount: amount(value), power: power, toughness: toughness)
        }
        TargetStatsUntilNextTurn { power, toughness } => {
            op!(TargetStatsUntilNextTurn, power: power, toughness: toughness)
        }
        SetBaseStats {
            subject,
            power,
            toughness,
        } => {
            op!(SetBaseStats, subject: name(subject), power: power.and_then(signed_stat),
                toughness: toughness.and_then(signed_stat))
        }
        SetBaseStatsPermanent {
            subject,
            power,
            toughness,
        } => {
            op!(SetBaseStatsPermanent, subject: name(subject), power: power.and_then(signed_stat),
                toughness: toughness.and_then(signed_stat))
        }
        CreatureStatsUntilNextTurn {
            filter,
            power,
            toughness,
        } => {
            op!(CreatureStatsUntilNextTurn, filter: creature_filter(filter), power: power, toughness: toughness)
        }
        ModifyPlayerCreatures {
            players,
            power,
            toughness,
            keywords,
        } => {
            op!(ModifyPlayerCreatures, players: name(players), power: power, toughness: toughness, keywords: keywords)
        }
        ModifyPlayerCreaturesScaled {
            players,
            value,
            power_per_count,
            toughness_per_count,
            create_if_at_least,
        } => op!(ModifyPlayerCreaturesScaled, players: name(players), value: name(value),
                power_per_count: power_per_count, toughness_per_count: toughness_per_count,
                create_if_at_least: create_if_at_least.map(|(minimum, token, count)| (minimum, token.identity(), count))),
        GrantKeywords { subject, keywords } => {
            op!(GrantKeywords, subject: name(subject), keywords: keywords)
        }
        GrantKeywordsUntilNextTurn { subject, keywords } => {
            op!(GrantKeywordsUntilNextTurn, subject: name(subject), keywords: keywords)
        }
        RemovePermanentGroupKeywords { filters, keywords } => {
            op!(RemovePermanentGroupKeywords, filters: filters, keywords: keywords)
        }
        RemovePlayerCreatureKeywords { players, keywords } => {
            op!(RemovePlayerCreatureKeywords, players: name(players), keywords: keywords)
        }
        PutCounters {
            subject,
            kind,
            amount,
        } => op!(PutCounters, subject: name(subject), kind: kind, amount: amount),
        PutCountersScaled {
            subject,
            kind,
            amount: value,
        } => op!(PutCountersScaled, subject: name(subject), kind: kind, amount: amount(value)),
        PutCountersOnTargetGroup {
            group,
            kind,
            amount,
        } => op!(PutCountersOnTargetGroup, group: group, kind: kind, amount: amount),
        PutCreatureCounters {
            filter,
            kind,
            amount,
        } => op!(PutCreatureCounters, filter: creature_filter(filter), kind: kind, amount: amount),
        PutCountersOnTargetsByController {
            relation,
            kind,
            amount,
        } => {
            op!(PutCountersOnTargetsByController, relation: name(relation), kind: kind, amount: amount)
        }
        PutPlayerCreatureCounters {
            players,
            kind,
            amount,
        } => op!(PutPlayerCreatureCounters, players: name(players), kind: kind, amount: amount),
        DistributeCounters { total, kind } => op!(DistributeCounters, total: total, kind: kind),
        DistributeCountersX { kind } => op!(DistributeCountersX, kind: kind),
        DistributeCountersAmongPermanents {
            total,
            kind,
            filter,
        } => op!(DistributeCountersAmongPermanents, total: total, kind: kind, filter: filter),
        PutRememberedPermanentCounters { kind, amount } => {
            op!(PutRememberedPermanentCounters, kind: kind, amount: amount)
        }
        Reflexive { ability } => op!(Reflexive, ability: ability),
        ReflexiveFight => op!(ReflexiveFight),
        CreateRole { token, subject } => with_role(op!(CreateRole, subject: name(subject)), token),
        CreateRoleReflexive { token, ability } => with_role(
            op!(CreateRoleReflexive, subject: "Targets", ability: ability),
            token,
        ),
        CreateRolesMatching { token, filter } => with_role(
            op!(CreateRolesMatching, filter: creature_filter(filter)),
            token,
        ),
        ReflexiveForExcessDamage { ability } => op!(ReflexiveForExcessDamage, ability: ability),
        ReflexiveSacrificedPower { ability } => op!(ReflexiveSacrificedPower, ability: ability),
        MayDiscardNonlandReflexive(ability) => op!(MayDiscardNonlandReflexive, ability: ability),
        MayDiscardAnyReflexive(ability) => op!(MayDiscardAnyReflexive, ability: ability),
        DiscardOneReflexiveManaValue(ability) => {
            op!(DiscardOneReflexiveManaValue, ability: ability)
        }
        DiscardOneNonlandReflexive(ability) => op!(DiscardOneNonlandReflexive, ability: ability),
        DiscardTwoNonlandReflexive(ability) => op!(DiscardTwoNonlandReflexive, ability: ability),
        DiscardExactlyReflexiveManaValue { amount, ability } => {
            op!(DiscardExactlyReflexiveManaValue, amount: amount, ability: ability)
        }
        ChooseObjects {
            kind:
                EffectChoiceKind::DamageAmongTargetGroup {
                    group,
                    amount: damage,
                },
            players,
            filter,
            amount,
            optional_skip,
        } => op!(ChooseObjects, kind: "DamageAmongTargetGroup", group: group, damage: damage,
                players: name(players), filter: filter, amount: amount, optional_skip: optional_skip),
        ChooseObjects {
            kind: EffectChoiceKind::PowerDifferenceBoost,
            players,
            filter,
            amount,
            optional_skip,
        } => op!(ChooseObjects, kind: "PowerDifferenceBoost", scope: "ChosenCreatures",
            players: name(players), filter: filter, amount: amount, optional_skip: optional_skip,
            stat_amount: json!({ "kind": "ChosenPowerDifference" }), keywords: Keywords::TRAMPLE, draws: true),
        ChooseObjects {
            kind,
            players,
            filter,
            amount,
            optional_skip,
        } => op!(ChooseObjects, kind: name(kind), players: name(players), filter: filter,
                amount: amount, optional_skip: optional_skip),
        ChooseHalf { kind } => op!(ChooseHalf, kind: name(kind), players: "Each"),
        ChooseHalfRoundedUp {
            players,
            kind,
            filter,
        } => {
            op!(ChooseHalfRoundedUp, players: name(players), kind: name(kind), filter: filter)
        }
        SelectGroup(group) => op!(SelectGroup, group: group),
        IfGift { promised, skip } => op!(IfGift, promised: promised, skip: skip),
        If { guard, skip } => op!(If, guard: name(guard), skip: skip),
        IfAmountAtLeast {
            value,
            minimum,
            skip,
        } => {
            op!(IfAmountAtLeast, value: amount(value), minimum: u64::try_from(minimum).ok(), skip: skip)
        }
        Skip(skip) => op!(Skip, skip: skip),
        IfKicked { skip } => op!(IfKicked, skip: skip),
        IfBargained { skip } => op!(IfBargained, skip: skip),
        CreateTokens {
            token,
            amount,
            tapped,
        } => op!(CreateTokens, token: token.identity(), amount: amount, tapped: tapped),
        Draw(players, amount) => op!(Draw, players: name(players), amount: amount),
        GainLife(players, amount) => op!(GainLife, players: name(players), amount: amount),
        _ => {
            // Preserve the pinned enum discriminant for coverage diagnostics. Fields on other
            // instructions are unavailable to adjudication until a typed export is added.
            let details = name(step);
            let opcode = details.split([' ', '(', '{']).next().unwrap();
            json!({ "op": opcode, "unsupported": true })
        }
    }
}

fn trigger_shape(condition: TriggerCondition) -> (&'static str, &'static [&'static str]) {
    use TriggerCondition::*;
    match condition {
        InZone { event, .. }
        | OncePerTurn(event)
        | OncePerIncarnation(event)
        | Granted(event)
        | DuringOpponentsTurn(event)
        | CastFromHand(event)
        | CastFromExile(event)
        | PlayFromOutsideOwnHand(event)
        | TreasureManaSpent(event)
        | ManaSpentBelowValue(event)
        | ManaSpent { event, .. }
        | When { event, .. }
        | InterveningIf { event, .. } => trigger_shape(*event),
        SpellCast { relation, .. } => (
            "SpellCast",
            match relation {
                CastRelation::You => &["own_cast"],
                CastRelation::Opponent => &["opposing_cast"],
                CastRelation::Any => &["cast"],
            },
        ),
        SpellCastOrLandPlayed
        | Expend(_)
        | ModalSpellCastByYou
        | FirstSpellKindOrOtherCreatureType { .. }
        | SpellCastUsingSourceMana(_) => ("SpellCast", &["own_cast"]),
        OpponentCastsOrActivatesChosenName => ("SpellCast", &["opposing_cast"]),
        DelayedSpellCastSourcePower
        | DelayedSpellCastAny
        | DelayedSpellCastSubtype(_)
        | DelayedSpellCastCreature
        | DelayedInstantSorceryCastManaValueAtMost { .. } => ("DelayedSpellCast", &["cast"]),
        SelfCast => ("SelfCast", &[]),
        SelfTargeted { .. }
        | FirstTargetedByController
        | Ward
        | OpponentTargetsControlledCreatureOrSpell
        | OpponentTargetsControlledCreature
        | ControlledAbilityTargetsPlayerOrPermanent
        | AbilityActivatedTargetingCreatureOrPlayer
        | CommittedCrime => ("Target", &["target"]),
        CardDrawn { .. } | LibrarySearched { .. } | ScryOrSurveil | DiscoveredYou => {
            ("Library", &["library"])
        }
        SelfDamaged
        | SelfDamagedAtLeast(_)
        | AttachedCreatureDamaged
        | CreatureDamaged { .. }
        | ControlledSpellDamagesSoleCreatureTarget
        | ControlledNoncombatDamageMatchesCreatureToughness
        | ExcessNoncombatDamageToCreatures { .. }
        | SourceDealtDamage
        | SourceDealtDamageAtLeast(_)
        | SourceDealtDamageToCreatureSubtype(_)
        | SourceDealtCombatDamage
        | SourceCombatDamagePlayerOrPlaneswalker
        | AttachedDealtCombatDamage
        | AttachedDealtCombatDamageToPlayer
        | ControlledCreatureCombatDamageOwnTurn
        | PlayerDamaged { .. }
        | AttachedPlayerDamaged
        | CombatDamageToController
        | LifeLost { .. }
        | LifeGained { .. }
        | LifeGainedOrLostOwnTurn => ("Damage", &["damage"]),
        SelfDies | SelfNontokenDies | SelfCreatureDies | SelfDiesWithCounters => {
            ("SelfDies", &["death"])
        }
        SelfLeaves
        | ChosenCreatureLeaves
        | PermanentLeaves(_)
        | BattlefieldDeparture(_)
        | BattlefieldDepartureBatch(_)
        | OtherControlledNonlandReturnedToOwnersHand => ("Leave", &["death"]),
        SelfEntersOrDies => ("SelfEntersOrDies", &["entry", "death"]),
        OtherControlledPermanentWithSubtypeDies { .. }
        | ControlledPermanentWithSubtypeDies(_)
        | ControlledPermanentWithSubtypeDiesAny(_)
        | ControlledLegendaryCreatureDies
        | AttachedCreatureDies
        | CreatureDiesWithCounters { .. }
        | CreatureDiesWithCounter { .. }
        | CreatureDies { .. }
        | CreatureDiesWithMaximumStat { .. }
        | CreatureDiesWithMaximumToughness { .. }
        | CreatureDiesBatch { .. }
        | CreatureDiesFiltered { .. }
        | CreatureDiesAttackState { .. }
        | PermanentDiesBatch { .. }
        | PermanentToGraveyard { .. }
        | DamagedCreatureDies
        | OpponentHighestPowerCreatureDies
        | SelfOrControlledPermanentDies(_)
        | ReturnDeath(_)
        | Sacrificed { .. }
        | SacrificedByOpponent { .. }
        | SacrificedByAny { .. }
        | CardsLeaveGraveyard
        | CardsLeaveGraveyardKinds(_)
        | CreatureCardLeavesYourGraveyard
        | CreatureCardsEnterYourGraveyard
        | PermanentCardsEnterYourGraveyard
        | LandCardsEnterYourGraveyardFromLibrary
        | CardsExiledFromBattlefieldOrGraveyard
        | ControlledCreaturesOrGraveyardCardsExiled => ("Death", &["death"]),
        OtherCreatureCounterPlacedByYou { .. }
        | CounterPlacedByYou { .. }
        | ControlledCreatureCountersPlaced { .. }
        | CounterBatchPlacedByYou { .. }
        | CounterPlacedByYouOnControlledSubtypes { .. }
        | CreatureCountersPutByYou
        | OtherCreatureCountersAdded { .. }
        | SelfCountersAdded { .. }
        | FirstSelfCountersAddedThisTurn { .. }
        | CounterThresholdCrossed { .. }
        | StateCounterAtLeast { .. } => ("Counters", &["counters"]),
        SelfEnters
        | SelfEntersUntapped
        | SelfEntersIfCast
        | SelfEntersIfCastByController
        | SelfEntersFromGraveyard
        | SelfEntersIfCastFromYourGraveyard
        | SelfEntersWithWebSlinging
        | SelfEvokedEnters
        | SelfEntersManaSpent { .. }
        | SelfNontokenEnters
        | SelfEntersOrTurnsFaceUp
        | SelfEntersOrTransforms
        | SelfGiftEnters => ("SelfEnters", &["entry"]),
        SelfEntersOrAttacks | SelfEntersOrAttacksWhileSaddled | SelfEntersOrBecomesTapped => {
            ("SelfEntersOrOther", &["entry", "combat", "tap"])
        }
        ArtifactEntersYou
        | OtherArtifactEntersYou
        | EnchantmentEntersYou
        | LandEntersYou
        | Eerie
        | OtherCreatureEntersYou
        | OtherCreatureEntersYouIfGreaterStats
        | CreatureEnters { .. }
        | CreatureEntersYouIfCast
        | CreatureEntersYou
        | OtherSubtypeEntersYou(_)
        | SubtypeEntersYou(_)
        | SubtypeEntersYouWithOthers { .. }
        | PermanentEntersYou { .. }
        | OtherFilteredEntersYou(_)
        | FilteredEntersYou(_)
        | FilteredEntersBatchYou { .. }
        | TokensEnterYou
        | TokensEnterOpponent
        | CreaturesFromGraveyardEnterYou { .. }
        | NontokenCreaturesEnterFromExile
        | ControlledPermanentEntersFrom(_)
        | CreaturesEnterYouWithoutManaSpent => ("Entry", &["entry"]),
        ControlledAuraAttachesToOpponentNonland | SelfBecomesAttachedToCreature => {
            ("Attachment", &["attachment"])
        }
        SelfBecomesTapped
        | OwnUntapStepUntaps
        | ControlledCreaturesBecomeTapped
        | ControlledPermanentsOfSubtypeTapped { .. }
        | ControlledCreatureFirstTapOwnTurn
        | OpponentCreatureTappedByYou { .. }
        | AttachedBecomesUntapped
        | AttachedCreatureBecomesTapped => ("Tap", &["tap"]),
        SelfDiscarded | SelfCycled | Discarded { .. } | DiscardedKinds { .. } => {
            ("Discard", &["library"])
        }
        AtStep { .. } => ("AtStep", &["step"]),
        Chapter { .. } => ("Chapter", &["chapter"]),
        Reflexive => ("Reflexive", &[]),
        DelayedTargetEvent => ("DelayedTargetEvent", &[]),
        _ => ("Other", &["unknown"]),
    }
}

fn guard_events(guard: StepGuard) -> &'static [&'static str] {
    use StepGuard::*;
    match guard {
        CreatureDied
        | OpponentControlledCreatureDied
        | PermanentLeftBattlefieldThisTurn
        | PermanentReturnedToYourHandThisTurn
        | VoidActive
        | CardExiledThisTurn => &["death"],
        GainedLife
        | GainedOrLostLife
        | GainedAndLostLife
        | OpponentLostLife
        | AnyPlayerCombatDamageAtLeast(_)
        | OpponentNoncombatDamageLastTurn => &["damage"],
        SourceUnsolved(other) => guard_events(*other),
        _ => &[],
    }
}

fn trigger_event_set(condition: TriggerCondition) -> BTreeSet<&'static str> {
    use TriggerCondition::*;
    let (_, base) = trigger_shape(condition);
    let mut events = base.iter().copied().collect::<BTreeSet<_>>();
    match condition {
        AtStep { guard, .. } => events.extend(guard_events(guard)),
        When { guard, event } | InterveningIf { guard, event } => {
            events.extend(guard_events(guard));
            events.extend(trigger_event_set(*event));
        }
        InZone { event, .. }
        | OncePerTurn(event)
        | OncePerIncarnation(event)
        | Granted(event)
        | DuringOpponentsTurn(event)
        | CastFromHand(event)
        | CastFromExile(event)
        | PlayFromOutsideOwnHand(event)
        | TreasureManaSpent(event)
        | ManaSpentBelowValue(event)
        | ManaSpent { event, .. } => events.extend(trigger_event_set(*event)),
        _ => (),
    }
    events
}

fn damage_replacement(effect: ReplacementSpec) -> bool {
    use ReplacementSpec::*;
    matches!(
        effect,
        DoubleControlledChosenTypeDamage
            | DoubleControlledSubtypeDamage(_)
            | ControlledSubtypeDamagePlus { .. }
            | DoubleCreatureDamage
            | DoubleEnteredCreatureDamage
            | DoubleOpponentDamage
            | ConditionalDoubleControlledNoncombatDamage { .. }
            | NoncombatDamagePlusSourcePower
            | NoncombatDamageToOpponentPlus(_)
            | ConditionalNoncombatDamageToOpponentPlus { .. }
            | NoncombatDamageToOpponentAtLeastSourcePower { .. }
            | ConditionalControlledDamageToOpponentPlus { .. }
            | ControlledDamageToOpponentPlusSourceCounters(_)
            | DoubleEquippedDamage
            | RedirectControlledDamageToSource
            | RedirectControllerDamageToEnchantedCreature
            | HealPreviousDamageToSelf
            | PreventOtherCreatureNoncombatDamage
            | PreventAllDamageToSelf
            | PreventSelfDamageWithCounters
            | PreventControlledOpponentDamageAndMill
    )
}

fn adverse_to_controller(step: &Instruction) -> bool {
    use Instruction::*;
    matches!(
        *step,
        LoseGame(PlayerSet::Controller | PlayerSet::Each)
            | LoseLife(PlayerSet::Controller | PlayerSet::Each, _)
            | LoseLifeScaled(PlayerSet::Controller | PlayerSet::Each, _)
            | Discard(PlayerSet::Controller | PlayerSet::Each, _)
            | ChooseObjects {
                kind: EffectChoiceKind::Sacrifice,
                players: PlayerSet::Controller | PlayerSet::Each,
                optional_skip: None,
                ..
            }
    )
}

fn static_shape(effect: StaticAbilityFragment) -> &'static str {
    use StaticAbilityFragment::*;
    match effect {
        ControlledSpellsUncounterable(_) => "ControlledSpellsUncounterable",
        StackItemsCannotBeCountered => "StackItemsCannotBeCountered",
        CantLoseGameAndOpponentsCantWin => "CantLoseGameAndOpponentsCantWin",
        CantDrawCards => "CantDrawCards",
        SkipEmptyLibraryDraws => "SkipEmptyLibraryDraws",
        DoubleDraw => "DoubleDraw",
        DoubleDrawExceptFirst => "DoubleDrawExceptFirst",
        ConditionalDoubleDraw(_) => "ConditionalDoubleDraw",
        AdditionalDrawWithAtMostOneCard => "AdditionalDrawWithAtMostOneCard",
        SelfGraveyardCastIf(_)
        | SelfGraveyardCastIfWithCounter { .. }
        | SelfGraveyardCastWithAdditionalCosts { .. } => "SelfGraveyardCast",
        OwnTurnGraveyardFlashbackExceptSubtype(_)
        | OwnTurnGraveyardSubtypeFlashback { .. }
        | GrantGraveyardBeamMeUp => "GrantGraveyardCast",
        ControlledInstantSorceryKeywords(_) | ControlledInstantSorcerySubtypeKeywords { .. } => {
            "GrantSpellKeywords"
        }
        PreventControlledPermanentGraveyardMove => "PreventControlledPermanentGraveyardMove",
        SaveOtherPlusOneCreatureFromDestruction => "SaveOtherPlusOneCreatureFromDestruction",
        ControlledPermanentsCannotBeSacrificed => "ControlledPermanentsCannotBeSacrificed",
        CounterProhibition(_) => "CounterProhibition",
        AttachedCounterProhibition => "AttachedCounterProhibition",
        AttachmentStats(_) => "AttachmentStats",
        AttachmentKeywords(_) => "AttachmentKeywords",
        StartYourEngines => "StartYourEngines",
        SpellCastLimit(_) => "SpellCastLimit",
        ReplaceLifePaymentWithLibraryExile => "ReplaceLifePaymentWithLibraryExile",
        _ => "Other",
    }
}

fn activation_cost_kind(additional: AdditionalCost) -> Value {
    json!({
        "kind": match additional.kind {
            EffectChoiceKind::Sacrifice => "Sacrifice",
            EffectChoiceKind::Discard => "Discard",
            _ => "Other",
        },
        "kinds": additional.filter.kinds,
        "other": additional.filter.other,
    })
}

fn attachment_stats(spec: EquipmentSpec) -> Value {
    json!({ "power": signed_stat(spec.stats.power), "toughness": signed_stat(spec.stats.toughness),
        "keywords": spec.keywords })
}

fn definition_metadata(card: Card) -> Value {
    let catalogue = catalogue();
    let definition = &catalogue.definitions[card.index()];
    let rules = &catalogue.rules[card.index()];
    let extras = rules.extras;
    let triggered: Vec<_> = definition
        .triggers
        .iter()
        .enumerate()
        .map(|(slot, trigger)| {
            let (condition, _) = trigger_shape(trigger.condition);
            let mut row = branch(trigger.targets, trigger.program);
            row["slot"] = json!(slot);
            row["condition"] = json!(condition);
            row["events"] = json!(trigger_event_set(trigger.condition));
            if let TriggerCondition::Chapter { number } = trigger.condition {
                row["chapter"] = json!(number);
            }
            row
        })
        .collect();
    let activated: Vec<_> = definition
        .activated
        .iter()
        .enumerate()
        .map(|(slot, ability)| {
            let cost = ability.cost;
            let mut row = branch(ability.targets, ability.program);
            row["slot"] = json!(slot);
            row["origin"] = json!(match ability.origin {
                ActivationOrigin::Battlefield => "Battlefield",
                ActivationOrigin::Hand => "Hand",
                ActivationOrigin::Graveyard | ActivationOrigin::GraveyardBottomLibrary =>
                    "Graveyard",
            });
            row["guard"] = json!(if matches!(ability.guard, ActivationGuard::Always) {
                "Always"
            } else {
                "Other"
            });
            row["sorcery"] = json!(ability.sorcery);
            row["cycling"] = json!(ability.cycling);
            row["cost"] = json!({
                "tap": cost.tap, "sacrifice": cost.sacrifice, "exile_self": cost.exile_self,
                "discard": cost.discard, "life": cost.life, "generic": cost.generic,
                "colored": cost.colored, "mana_component": cost.mana_component,
                "additional": cost.additional.map(activation_cost_kind),
                "has_additional": cost.additional.is_some(),
                "remove": cost.remove, "loyalty": cost.loyalty,
            });
            row
        })
        .collect();
    let mut statics = BTreeSet::new();
    let mut uncounterable_kinds = 0u16;
    let mut counter_prohibition_kinds = 0u16;
    for group in rules
        .static_groups
        .iter()
        .chain(extras.static_ability_groups)
    {
        for &fragment in group.fragments {
            statics.insert(static_shape(fragment));
            match fragment {
                StaticAbilityFragment::ControlledSpellsUncounterable(kinds) => {
                    uncounterable_kinds |= kinds;
                }
                StaticAbilityFragment::CounterProhibition(kinds) => {
                    counter_prohibition_kinds |= kinds;
                }
                _ => {}
            }
        }
    }
    let has_damage_replacement = extras
        .replacement_effects
        .iter()
        .copied()
        .any(damage_replacement);
    let has_counter_replacement = extras.replacement_effects.iter().any(|effect| {
        matches!(
            effect,
            ReplacementSpec::Counters { .. }
                | ReplacementSpec::CountersPlacedByController
                | ReplacementSpec::ControlledArtifactCountersPlaced { .. }
                | ReplacementSpec::ControlledCreatureCountersPlacedByController { .. }
                | ReplacementSpec::DoubleCountersPlacedByController { .. }
        )
    });
    // Entry costs are sunk on the current battlefield. In-play trigger
    // drawbacks or a rules restriction can make disposing of this body useful.
    let has_harmful_static =
        statics.contains("SpellCastLimit") || statics.contains("CantDrawCards");
    let has_negative_body = has_harmful_static
        || definition.triggers.iter().any(|trigger| {
            let (condition, _) = trigger_shape(trigger.condition);
            matches!(condition, "AtStep" | "SpellCast" | "Entry" | "Other")
                && trigger.program.iter().any(adverse_to_controller)
        });
    let mut alternate_permissions = BTreeSet::new();
    for (condition, label) in [
        (card.flashback_cost().is_some(), "Flashback"),
        (extras.harmonize_cost.is_some(), "Harmonize"),
        (extras.beam_me_up_cost.is_some(), "BeamMeUp"),
        (extras.self_exile_cast, "Exile"),
        (statics.contains("SelfGraveyardCast"), "SelfGraveyardCast"),
        (statics.contains("GrantGraveyardCast"), "GrantGraveyardCast"),
    ] {
        if condition {
            alternate_permissions.insert(label);
        }
    }
    let mut subtypes = BTreeSet::new();
    if let Some((_, original)) = definition.info.type_line.split_once(" — ") {
        for subtype in original.split_whitespace() {
            if card.has_subtype(subtype) {
                subtypes.insert(subtype);
            }
        }
        if original.contains("Time Lord") && card.has_subtype("Time Lord") {
            subtypes.insert("Time Lord");
        }
    }
    let aura = rules.aura.or(extras.aura).map(|aura| {
        let mut stats = attachment_stats(aura.bonus);
        stats["kinds"] = json!(aura.kinds);
        stats["relation"] = json!(aura.relation);
        stats
    });
    let is_simple_creature = card.is_creature()
        && definition.triggers.is_empty()
        && definition
            .activated
            .iter()
            .all(|ability| matches!(ability.program, [Instruction::AddMana(_)]))
        && statics.is_empty()
        && extras.replacement_effects.is_empty()
        && extras.live_static_effects.is_empty()
        && extras.static_modifiers.is_empty()
        && extras.combat_restriction.is_none()
        && extras.zone_replacement.is_none();
    json!({
        "identity": card.identity(), "name": card.name(), "kinds": definition.kind, "keywords": card.keywords(),
        "subtypes": subtypes, "changeling": card.keywords().contains(Keywords::CHANGELING),
        "is_simple_creature": is_simple_creature, "basic_land": card.is_basic_land(),
        "triggered": triggered, "activated": activated, "statics": statics,
        "uncounterable_kinds": uncounterable_kinds, "cannot_be_countered": card.cannot_be_countered(),
        "equipment": extras.equipment.map(attachment_stats), "aura": aura,
        "has_damage_replacement": has_damage_replacement,
        "counter_prohibition_kinds": counter_prohibition_kinds,
        "attached_counter_prohibition": statics.contains("AttachedCounterProhibition"),
        "has_counter_replacement": has_counter_replacement,
        "has_harmful_static": has_harmful_static,
        "has_negative_body": has_negative_body,
        "has_zone_replacement": extras.zone_replacement.is_some(),
        "has_static_modifiers": !extras.static_modifiers.is_empty() || !extras.live_static_effects.is_empty(),
        "replacements": extras.replacement_effects.iter().map(|item| {
            if damage_replacement(*item) { "Damage" } else { "Other" }
        }).collect::<Vec<_>>(),
        "alternate_permissions": alternate_permissions,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let output = env::args_os().nth(1).ok_or("expected output file path")?;
    let catalogue = catalogue();
    let mut cards = serde_json::Map::new();
    let mut definitions = serde_json::Map::new();
    for card in Card::catalogue().filter(|card| card.is_supported()) {
        if definitions
            .insert(card.identity().to_owned(), definition_metadata(card))
            .is_some()
        {
            return Err(format!("duplicate definition identity {}", card.identity()).into());
        }
        let definition = &catalogue.definitions[card.index()];
        let (plain, modes) = match definition.effect {
            Effect::Spell(targets, program) => (branch(targets, program), Vec::new()),
            Effect::Modal(modes) => (
                Value::Null,
                modes
                    .iter()
                    .map(|mode| branch(mode.targets, mode.program))
                    .collect(),
            ),
            _ => continue,
        };
        let reflexives = definition
            .triggers
            .iter()
            .enumerate()
            .filter(|(_, trigger)| matches!(trigger.condition, TriggerCondition::Reflexive))
            .map(|(slot, trigger)| (slot.to_string(), branch(trigger.targets, trigger.program)))
            .collect::<serde_json::Map<_, _>>();
        let extras = catalogue.rules[card.index()].extras;
        let card_info = card.info();
        let row = json!({
            "name": card.name(),
            "oracle_id": card_info.oracle_id,
            "type_line": card_info.type_line,
            "standard_legal": card_info.standard_legal,
            "plain": plain, "modes": modes, "reflexives": reflexives,
            "has_gift": extras.gift.is_some(),
            "has_additional_cost": extras.additional_cost.is_some(),
            "payment_side_effects": card.has_convoke() || card.has_improvise()
                || card.has_bargain() || extras.collect_evidence.is_some()
                || extras.additional_cost.is_some() || extras.kicker_additional_cost.is_some()
                || extras.waterbend_additional.is_some(),
        });
        if cards.insert(card.identity().to_owned(), row).is_some() {
            return Err(format!("duplicate spell identity {}", card.identity()).into());
        }
    }
    let mut output = BufWriter::new(File::create(output)?);
    serde_json::to_writer(
        &mut output,
        &json!({ "catalogue_version": CATALOGUE_VERSION, "cards": cards, "definitions": definitions }),
    )?;
    use std::io::Write;
    output.flush()?;
    Ok(())
}
