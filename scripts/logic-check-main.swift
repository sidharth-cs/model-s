import Foundation

@main
struct LogicCheckMain {
    static func main() {
        do {
            try runModelChoiceChecks()
            try runPaintQuantChecks()
            try runPlainScheduleChecks()
            print("logic checks passed")
        } catch {
            fputs("\(error)\n", stderr)
            exit(1)
        }
    }
}
