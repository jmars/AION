port module Main exposing (main)

{-| The Aion web client, in Elm.

Four panes, one contract. The contract is the frozen event schema on memory node
`handoff-aion-webui-ctx` obs 3; every outbound message the server sends is
decoded here (`eventDecoder`), and an unknown or malformed frame is surfaced as
a decode error rather than silently dropped. The panes:

1. THE AGENT PANE — an xterm.js terminal, driven through the `termWrite` port.
   It renders `reply` (the agent's SPOKEN output, its own window) and the
   session/status/sleep/error lines. It is not an input surface.
2. THE USER PANE — this module's own textarea (see `userPane`): a plain input
   posting `{"type":"hear"}`. It is deliberately NOT xterm — xterm-as-keyboard
   is the "weird hack" the human ruled out (README).
3. THE DMN+CEN PANE — a second xterm.js terminal via the same port: the per-tick
   stream (gate/goal/proof/residue, crossings, quarantine, voice, act) with every
   consult rendered by VERDICT and colour-coded.
4. THE VISUALISATION — `viz`: the triple network DMN/CEN/SN in Elm SVG, with the
   consult edge lit by the tick's verdict, the SN switch drawn as `a` against its
   setpoint `S` with the collapse guard `c`, and a meter row for arousal and the
   working set.

The socket lives in index.html's glue: it parses each frame and pushes the raw
`Json.Decode.Value` into `socketEvent`; Elm decodes it here. Elm never touches
the DOM of a terminal and never speaks to the socket directly.
-}

import Browser
import Dict exposing (Dict)
import Html exposing (Html, button, div, p, span, text, textarea)
import Html.Attributes as A
import Html.Events as E
import Json.Decode as D
import Json.Encode as Encode
import Svg exposing (Svg, circle, g, line, rect, svg, text_)
import Svg.Attributes as SA


-- PORTS --------------------------------------------------------------------


{-| One decoded frame from the socket, as a raw JSON value. -}
port socketEvent : (D.Value -> msg) -> Sub msg


{-| One text frame to send on the socket. -}
port socketSend : Encode.Value -> Cmd msg


{-| One line for one of the two terminals. `pane` is "agent" or "stream";
`cls` is the line's kind (reply, gate, heard, ok, reframed, question,
declined, status, sleep, error, session) and the glue maps it to a colour.
-}
port termWrite : { pane : String, line : String, cls : String } -> Cmd msg



-- THE SCHEMA ---------------------------------------------------------------
-- Every field below is named in the frozen schema; nothing is invented here and
-- nothing is optional that the schema marks required. Elm fields cannot start
-- with an uppercase letter, so the wire's `S` arrives as `setpoint` and `c` as
-- `cann` (the decoder names the wire key explicitly).


type alias Session =
    { label : String
    , level : Int
    , tier : String
    , tick : Int
    }


type alias Crossing =
    { eventId : String
    , cls : String
    , arrival : Int
    , admittedTick : Int
    , salience : Float
    , arousal : Float
    , text : String
    }


type alias Quarantine =
    { id : String
    , reason : String
    }


type alias Voice =
    { text : String
    , formal : Bool
    }


type alias Reply =
    { text : String
    , reason : String
    , mode : String
    }


type alias Consult =
    { verdict : String
    , kind : String
    , why : String
    , signals : Dict String Float
    , goal : String
    , grounded : String
    , rule : String
    , residue : Int
    , text : String
    , canon : Bool
    }


type alias Act =
    { sexpr : String
    , reason : String
    }


type alias Sn =
    { mode : String
    , attn : Float
    , setpoint : Float
    , cann : Float
    }


type alias Subjects =
    { held : Int
    , admitted : Int
    , emitted : Int
    , ownTail : Float
    }


type alias Counters =
    { consults : Int
    , reframes : Int
    , drops : Int
    , questions : Int
    , internalTicks : Int
    , externalTicks : Int
    , heard : Int
    }


type alias Tick =
    { tick : Int
    , gate : String
    , goal : String
    , proof : String
    , residue : Int
    , invariant : String
    , invDelta : String
    , arousal : Float
    , crossings : List Crossing
    , quarantine : List Quarantine
    , voice : List Voice
    , reply : Maybe Reply
    , consult : Maybe Consult
    , act : List Act
    , sn : Sn
    , subjects : Maybe Subjects
    , counters : Counters
    }


type Event
    = SessionEvent Session
    | TickEvent Tick
    | StatusEvent (List String)
    | SleepEvent (List String)
    | ErrorEvent String



-- DECODERS ----------------------------------------------------------------


andMap : D.Decoder a -> D.Decoder (a -> b) -> D.Decoder b
andMap =
    D.map2 (|>)


sessionDecoder : D.Decoder Session
sessionDecoder =
    D.succeed Session
        |> andMap (D.field "label" D.string)
        |> andMap (D.field "level" D.int)
        |> andMap (D.field "tier" D.string)
        |> andMap (D.field "tick" D.int)


crossingDecoder : D.Decoder Crossing
crossingDecoder =
    D.succeed Crossing
        |> andMap (D.field "event_id" D.string)
        |> andMap (D.field "cls" D.string)
        |> andMap (D.field "arrival" D.int)
        |> andMap (D.field "admitted_tick" D.int)
        |> andMap (D.field "salience" D.float)
        |> andMap (D.field "arousal" D.float)
        |> andMap (D.field "text" D.string)


quarantineDecoder : D.Decoder Quarantine
quarantineDecoder =
    D.succeed Quarantine
        |> andMap (D.field "id" D.string)
        |> andMap (D.field "reason" D.string)


voiceDecoder : D.Decoder Voice
voiceDecoder =
    D.succeed Voice
        |> andMap (D.field "text" D.string)
        |> andMap (D.field "formal" D.bool)


replyDecoder : D.Decoder Reply
replyDecoder =
    D.succeed Reply
        |> andMap (D.field "text" D.string)
        |> andMap (D.field "reason" D.string)
        |> andMap (D.field "mode" D.string)


consultDecoder : D.Decoder Consult
consultDecoder =
    D.succeed Consult
        |> andMap (D.field "verdict" D.string)
        |> andMap (D.field "kind" D.string)
        |> andMap (D.field "why" D.string)
        |> andMap (D.field "signals" (D.dict D.float))
        |> andMap (D.field "goal" D.string)
        |> andMap (D.field "grounded" D.string)
        |> andMap (D.field "rule" D.string)
        |> andMap (D.field "residue" D.int)
        |> andMap (D.field "text" D.string)
        |> andMap (D.field "canon" D.bool)


actDecoder : D.Decoder Act
actDecoder =
    D.succeed Act
        |> andMap (D.field "sexpr" D.string)
        |> andMap (D.field "reason" D.string)


snDecoder : D.Decoder Sn
snDecoder =
    D.succeed Sn
        |> andMap (D.field "mode" D.string)
        |> andMap (D.field "a" D.float)
        |> andMap (D.field "S" D.float)
        |> andMap (D.field "c" D.float)


subjectsDecoder : D.Decoder Subjects
subjectsDecoder =
    D.succeed Subjects
        |> andMap (D.field "held" D.int)
        |> andMap (D.field "admitted" D.int)
        |> andMap (D.field "emitted" D.int)
        |> andMap (D.field "own_tail" D.float)


countersDecoder : D.Decoder Counters
countersDecoder =
    D.succeed Counters
        |> andMap (D.field "consults" D.int)
        |> andMap (D.field "reframes" D.int)
        |> andMap (D.field "drops" D.int)
        |> andMap (D.field "questions" D.int)
        |> andMap (D.field "internal_ticks" D.int)
        |> andMap (D.field "external_ticks" D.int)
        |> andMap (D.field "heard" D.int)


tickDecoder : D.Decoder Tick
tickDecoder =
    D.succeed Tick
        |> andMap (D.field "tick" D.int)
        |> andMap (D.field "gate" D.string)
        |> andMap (D.field "goal" D.string)
        |> andMap (D.field "proof" D.string)
        |> andMap (D.field "residue" D.int)
        |> andMap (D.field "invariant" D.string)
        |> andMap (D.field "inv_delta" D.string)
        |> andMap (D.field "arousal" D.float)
        |> andMap (D.field "crossings" (D.list crossingDecoder))
        |> andMap (D.field "quarantine" (D.list quarantineDecoder))
        |> andMap (D.field "voice" (D.list voiceDecoder))
        |> andMap (D.field "reply" (D.nullable replyDecoder))
        |> andMap (D.field "consult" (D.nullable consultDecoder))
        |> andMap (D.field "act" (D.list actDecoder))
        |> andMap (D.field "sn" snDecoder)
        |> andMap (D.field "subjects" (D.nullable subjectsDecoder))
        |> andMap (D.field "counters" countersDecoder)


eventDecoder : D.Decoder Event
eventDecoder =
    D.field "type" D.string
        |> D.andThen
            (\kind ->
                case kind of
                    "session" ->
                        D.map SessionEvent sessionDecoder

                    "tick" ->
                        D.map TickEvent tickDecoder

                    "status" ->
                        D.map StatusEvent (D.field "lines" (D.list D.string))

                    "sleep" ->
                        D.map SleepEvent (D.field "lines" (D.list D.string))

                    "error" ->
                        D.map ErrorEvent (D.field "message" D.string)

                    other ->
                        D.fail ("unknown event type " ++ other)
            )



-- ENCODERS (the inbound half of the schema) --------------------------------


hear : String -> Encode.Value
hear body =
    Encode.object
        [ ( "type", Encode.string "hear" )
        , ( "text", Encode.string body )
        ]


statusRequest : Encode.Value
statusRequest =
    Encode.object [ ( "type", Encode.string "status" ) ]


sleepRequest : Encode.Value
sleepRequest =
    Encode.object [ ( "type", Encode.string "sleep" ) ]



-- MODEL --------------------------------------------------------------------


type alias Model =
    { connected : Bool
    , session : Maybe Session
    , last : Maybe Tick
    , history : List Tick
    , verdicts : Dict String Int
    , input : String
    , error : Maybe String
    }


init : () -> ( Model, Cmd Msg )
init _ =
    ( { connected = False
      , session = Nothing
      , last = Nothing
      , history = []
      , verdicts = Dict.empty
      , input = ""
      , error = Nothing
      }
    , Cmd.none
    )



-- UPDATE -------------------------------------------------------------------


type Msg
    = Socket D.Value
    | InputChanged String
    | Send
    | AskStatus
    | AskSleep
    | Noop


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case msg of
        Noop ->
            ( model, Cmd.none )

        Socket value ->
            applyEvent (D.decodeValue eventDecoder value) model

        InputChanged body ->
            ( { model | input = body }, Cmd.none )

        Send ->
            let
                body =
                    String.trim model.input
            in
            if String.isEmpty body then
                ( model, Cmd.none )

            else
                ( { model | input = "" }
                , Cmd.batch
                    [ socketSend (hear body)
                    , write "stream" "you" ("you      " ++ body)
                    ]
                )

        AskStatus ->
            ( model, socketSend statusRequest )

        AskSleep ->
            ( model, socketSend sleepRequest )


applyEvent : Result D.Error Event -> Model -> ( Model, Cmd Msg )
applyEvent result model =
    case result of
        Err err ->
            ( { model | error = Just (D.errorToString err) }
            , write "stream" "error" ("decode error: " ++ D.errorToString err)
            )

        Ok event ->
            case event of
                SessionEvent session ->
                    ( { model | session = Just session, connected = True, error = Nothing }
                    , write "agent"
                        "session"
                        ("session  "
                            ++ session.label
                            ++ "  level "
                            ++ String.fromInt session.level
                            ++ "  tier "
                            ++ session.tier
                            ++ "  at t"
                            ++ String.fromInt session.tick
                        )
                    )

                TickEvent tick ->
                    let
                        streamCmds =
                            List.map (\row -> write "stream" row.cls row.line) (streamLines tick)

                        agentCmds =
                            case tick.reply of
                                Just reply ->
                                    [ write "agent" "reply" reply.text ]

                                Nothing ->
                                    []

                        verdicts =
                            case tick.consult of
                                Just consult ->
                                    Dict.update consult.verdict
                                        (\seen -> Just (Maybe.withDefault 0 seen + 1))
                                        model.verdicts

                                Nothing ->
                                    model.verdicts
                    in
                    ( { model
                        | last = Just tick
                        , history = List.take 120 (tick :: model.history)
                        , verdicts = verdicts
                      }
                    , Cmd.batch (streamCmds ++ agentCmds)
                    )

                StatusEvent lines ->
                    ( model, writeLines "agent" "status" lines )

                SleepEvent lines ->
                    ( model, writeLines "agent" "sleep" lines )

                ErrorEvent message ->
                    ( { model | error = Just message }
                    , write "agent" "error" ("error: " ++ message)
                    )



-- THE STREAM, RENDERED FROM THE TICK ---------------------------------------


type alias Row =
    { cls : String
    , line : String
    }


streamLines : Tick -> List Row
streamLines tick =
    { cls = "gate"
    , line =
        "t"
            ++ pad4 tick.tick
            ++ "  gate="
            ++ tick.gate
            ++ "  goal="
            ++ tick.goal
            ++ "  "
            ++ tick.proof
            ++ "  residue="
            ++ String.fromInt tick.residue
            ++ "  inv_delta="
            ++ tick.invDelta
            ++ "  inv="
            ++ tick.invariant
    }
        :: (List.map crossingRow tick.crossings
                ++ List.map quarantineRow tick.quarantine
                ++ List.map voiceRow tick.voice
                ++ (case tick.consult of
                        Just consult ->
                            [ consultRow consult ]

                        Nothing ->
                            []
                   )
                ++ List.map actRow tick.act
           )


crossingRow : Crossing -> Row
crossingRow crossing =
    { cls = "heard"
    , line =
        "  heard  "
            ++ crossing.eventId
            ++ " "
            ++ crossing.cls
            ++ "  arrived t"
            ++ String.fromInt crossing.arrival
            ++ " -> crossed t"
            ++ String.fromInt crossing.admittedTick
            ++ "  salience="
            ++ fixed 3 crossing.salience
            ++ "  arousal="
            ++ fixed 3 crossing.arousal
            ++ "  \u{00AB}"
            ++ crossing.text
            ++ "\u{00BB}"
    }


quarantineRow : Quarantine -> Row
quarantineRow held =
    { cls = "wait", line = "  wait   " ++ held.id ++ " held by the guard: " ++ held.reason }


voiceRow : Voice -> Row
voiceRow voice =
    { cls = "voice"
    , line = "         voice  " ++ voice.text ++ (if voice.formal then "  [formal]" else "")
    }


consultRow : Consult -> Row
consultRow consult =
    { cls = consult.verdict
    , line =
        "         consult  "
            ++ consult.verdict
            ++ label consult.verdict
            ++ "  kind="
            ++ consult.kind
            ++ "  goal="
            ++ consult.goal
            ++ "  residue="
            ++ String.fromInt consult.residue
            ++ (if consult.canon then "  canon" else "")
            ++ "  -- "
            ++ consult.why
    }


actRow : Act -> Row
actRow act =
    { cls = "act", line = "         act    " ++ act.sexpr ++ " -> refused: " ++ act.reason }


label : String -> String
label verdict =
    case verdict of
        "ok" ->
            " (accept)"

        "declined" ->
            " (REJECT)"

        "question" ->
            " (asks)"

        "reframed" ->
            " (reframed)"

        _ ->
            ""


pad4 : Int -> String
pad4 n =
    String.padLeft 4 '0' (String.fromInt n)


fixed : Int -> Float -> String
fixed places value =
    let
        scale =
            10 ^ toFloat places

        scaled =
            round (value * scale)
    in
    String.fromInt (scaled // round scale)
        ++ "."
        ++ String.padLeft places '0' (String.fromInt (modBy (round scale) scaled))


write : String -> String -> String -> Cmd Msg
write pane cls line =
    termWrite { pane = pane, line = line, cls = cls }


writeLines : String -> String -> List String -> Cmd Msg
writeLines pane cls lines =
    Cmd.batch (List.map (write pane cls) lines)



-- SUBSCRIPTIONS ------------------------------------------------------------


subscriptions : Model -> Sub Msg
subscriptions _ =
    socketEvent Socket



-- VIEW ---------------------------------------------------------------------


view : Model -> Html Msg
view model =
    div [ A.class "elm-shell" ]
        [ userPane model
        , viz model
        ]


userPane : Model -> Html Msg
userPane model =
    div [ A.class "user-pane" ]
        [ div [ A.class "pane-head" ]
            [ span [ A.class "pane-title" ] [ text "you" ]
            , span [ A.class "pane-note" ]
                [ text
                    (if model.connected then
                        "connected"

                     else
                        "connecting\u{2026}"
                    )
                ]
            ]
        , textarea
            [ A.class "composer"
            , A.placeholder "say something \u{2014} Enter sends, Shift+Enter is a newline"
            , A.value model.input
            , E.onInput InputChanged
            , E.preventDefaultOn "keydown" sendOnEnter
            ]
            []
        , div [ A.class "composer-row" ]
            [ button [ A.class "send", E.onClick Send ] [ text "send" ]
            , button [ A.class "quiet", E.onClick AskStatus ] [ text "status" ]
            , button [ A.class "quiet", E.onClick AskSleep ] [ text "sleep" ]
            , case model.error of
                Just message ->
                    span [ A.class "error" ] [ text message ]

                Nothing ->
                    text ""
            ]
        ]


{-| Enter sends; Shift+Enter falls through to the browser, which inserts the
newline. A keydown that is not Enter is not prevented either.
-}
sendOnEnter : D.Decoder ( Msg, Bool )
sendOnEnter =
    D.map
        (\( key, shift ) ->
            if key == "Enter" && not shift then
                ( Send, True )

            else
                ( Noop, False )
        )
        (D.map2 Tuple.pair (D.field "key" D.string) (D.field "shiftKey" D.bool))


viz : Model -> Html Msg
viz model =
    let
        tick =
            model.last

        consult =
            Maybe.andThen .consult tick

        sn =
            Maybe.map .sn tick

        subjects =
            Maybe.andThen .subjects tick

        counters =
            Maybe.map .counters tick

        arousal =
            Maybe.map .arousal tick |> Maybe.withDefault 0

        consultColour =
            case consult of
                Just value ->
                    verdictColour value.verdict

                Nothing ->
                    "#2a3340"

        modeColour =
            case sn of
                Just value ->
                    if value.mode == "internal" then
                        "#d9a13b"

                    else
                        "#3fa66a"

                Nothing ->
                    "#2a3340"

        held =
            Maybe.map .held subjects |> Maybe.withDefault 0

        consults =
            Maybe.map .consults counters |> Maybe.withDefault 0

        dmnRadius =
            24 + 2.2 * toFloat (min 8 held)

        cenRadius =
            24 + 2.2 * toFloat (min 8 consults)

        snRadius =
            22
    in
    svg [ SA.viewBox "0 0 520 300", SA.class "viz" ]
        [ rect [ SA.x "0", SA.y "0", SA.width "520", SA.height "300", SA.rx "10", SA.fill "#0b0f14" ] []
        , line [ SA.x1 "110", SA.y1 "92", SA.x2 "410", SA.y2 "92", SA.stroke consultColour, SA.strokeWidth (if consult == Nothing then "1.5" else "3"), SA.strokeLinecap "round" ] []
        , line [ SA.x1 "110", SA.y1 "92", SA.x2 "260", SA.y2 "196", SA.stroke "#2f3b4a", SA.strokeWidth "1.5" ] []
        , line [ SA.x1 "410", SA.y1 "92", SA.x2 "260", SA.y2 "196", SA.stroke modeColour, SA.strokeWidth "1.5" ] []
        , node "DMN" 110 92 dmnRadius "#4a7fb5"
        , node "CEN" 410 92 cenRadius "#8b6fb5"
        , node "SN" 260 196 snRadius modeColour
        , text_ [ SA.x "110", SA.y "146", SA.fill "#9aa7b8", SA.fontSize "11", SA.fontFamily "ui-monospace, monospace", SA.textAnchor "middle" ]
            [ text ("held " ++ String.fromInt held
                ++ " adm " ++ String.fromInt (Maybe.map .admitted subjects |> Maybe.withDefault 0)
                ++ " emit " ++ String.fromInt (Maybe.map .emitted subjects |> Maybe.withDefault 0)) ]
        , text_ [ SA.x "410", SA.y "146", SA.fill "#9aa7b8", SA.fontSize "11", SA.fontFamily "ui-monospace, monospace", SA.textAnchor "middle" ]
            [ text ("consults " ++ String.fromInt consults ++ " \u{00B7} " ++ verdictOf consult) ]
        , snSwitch sn
        , text_ [ SA.x "260", SA.y "252", SA.fill "#c8d2df", SA.fontSize "11", SA.fontFamily "ui-monospace, monospace", SA.textAnchor "middle" ]
            [ text (snLine sn) ]
        , meters arousal subjects
        , verdictLegend model.verdicts
        ]


node : String -> Float -> Float -> Float -> String -> Svg Msg
node name x y radius stroke =
    g []
        [ circle [ SA.cx (String.fromFloat x), SA.cy (String.fromFloat y), SA.r (String.fromFloat radius), SA.fill "#151d27", SA.stroke stroke, SA.strokeWidth "2" ] []
        , text_ [ SA.x (String.fromFloat x), SA.y (String.fromFloat (y + 4)), SA.fill "#e6edf5", SA.fontSize "13", SA.fontFamily "ui-monospace, monospace", SA.textAnchor "middle" ]
            [ text name ]
        ]


{-| The SN switch, drawn: a track from 0 to 1 with the switch position `a` and
the setpoint `S` on it, and the collapse guard `c` as the band the switch must
stay out of.
-}
snSwitch : Maybe Sn -> Svg Msg
snSwitch maybeSn =
    let
        value =
            Maybe.withDefault { mode = "external", attn = 0, setpoint = 0, cann = 0 } maybeSn

        x0 =
            150

        x1 =
            370

        track y =
            line [ SA.x1 (String.fromFloat x0), SA.y1 (String.fromFloat y), SA.x2 (String.fromFloat x1), SA.y2 (String.fromFloat y), SA.stroke "#2f3b4a", SA.strokeWidth "4", SA.strokeLinecap "round" ] []

        at fraction y =
            x0 + (x1 - x0) * clamp 0 1 fraction

        guardX =
            at value.cann 186

        setpointX =
            at value.setpoint 186

        switchX =
            at value.attn 186

        guardColour =
            if value.cann > 0 then
                "#d96a6a"

            else
                "#2a3340"
    in
    g []
        [ track 186
        , circle [ SA.cx (String.fromFloat guardX), SA.cy "186", SA.r "9", SA.fill "none", SA.stroke guardColour, SA.strokeWidth "2" ] []
        , line [ SA.x1 (String.fromFloat setpointX), SA.y1 "178", SA.x2 (String.fromFloat setpointX), SA.y2 "194", SA.stroke "#8b6fb5", SA.strokeWidth "2" ] []
        , circle [ SA.cx (String.fromFloat switchX), SA.cy "186", SA.r "6", SA.fill (if value.mode == "internal" then "#d9a13b" else "#3fa66a") ] []
        ]


snLine : Maybe Sn -> String
snLine maybeSn =
    case maybeSn of
        Just value ->
            "SN "
                ++ value.mode
                ++ "  a="
                ++ fixed 2 value.attn
                ++ "  S="
                ++ fixed 2 value.setpoint
                ++ "  c="
                ++ fixed 2 value.cann

        Nothing ->
            "SN  (no tick yet)"


verdictOf : Maybe Consult -> String
verdictOf maybeConsult =
    case maybeConsult of
        Just value ->
            value.verdict

        Nothing ->
            "no consult"


verdictColour : String -> String
verdictColour verdict =
    case verdict of
        "ok" ->
            "#3fa66a"

        "reframed" ->
            "#d9a13b"

        "question" ->
            "#4a7fb5"

        "declined" ->
            "#d96a6a"

        _ ->
            "#2a3340"


meters : Float -> Maybe Subjects -> Svg Msg
meters arousal subjects =
    let
        bar labelText fraction y colour =
            g []
                [ text_ [ SA.x "24", SA.y (String.fromFloat (y + 9)), SA.fill "#9aa7b8", SA.fontSize "10", SA.fontFamily "ui-monospace, monospace" ] [ text labelText ]
                , rect [ SA.x "96", SA.y (String.fromFloat y), SA.width "120", SA.height "9", SA.rx "4", SA.fill "#1b2430" ] []
                , rect [ SA.x "96", SA.y (String.fromFloat y), SA.width (String.fromFloat (120 * clamp 0 1 fraction)), SA.height "9", SA.rx "4", SA.fill colour ] []
                , text_ [ SA.x "224", SA.y (String.fromFloat (y + 9)), SA.fill "#c8d2df", SA.fontSize "10", SA.fontFamily "ui-monospace, monospace" ] [ text (fixed 2 fraction) ]
                ]

        ownTail =
            Maybe.map .ownTail subjects |> Maybe.withDefault 0
    in
    g []
        [ bar "arousal" arousal 266 "#4a7fb5"
        , bar "own tail" ownTail 281 "#8b6fb5"
        ]


verdictLegend : Dict String Int -> Svg Msg
verdictLegend verdicts =
    let
        row x verdict =
            g []
                [ rect [ SA.x (String.fromFloat x), SA.y "266", SA.width "10", SA.height "10", SA.rx "2", SA.fill (verdictColour verdict) ] []
                , text_ [ SA.x (String.fromFloat (x + 15)), SA.y "275", SA.fill "#c8d2df", SA.fontSize "10", SA.fontFamily "ui-monospace, monospace" ]
                    [ text (verdict ++ " " ++ String.fromInt (Maybe.withDefault 0 (Dict.get verdict verdicts))) ]
                ]

        counts =
            [ "ok", "reframed", "question", "declined" ]
    in
    g [] (List.indexedMap (\index verdict -> row (270 + toFloat index * 62) verdict) counts)



-- MAIN ---------------------------------------------------------------------


main : Program () Model Msg
main =
    Browser.element
        { init = init
        , update = update
        , subscriptions = subscriptions
        , view = view
        }
